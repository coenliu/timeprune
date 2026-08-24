import argparse
from pathlib import Path
import json
from datetime import datetime
import sys
sys.path.append("../..")
from tqdm import tqdm
import os
from meta_prompt import finance_classification_metaprompt_generation, parse_cls_response
from evaluation.utils import (
    save_to_json,
    calculate_acc
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset_folder", type=str, default="", help=""
)
parser.add_argument(
    "--save_path", type=str, default="out-sampled", help=""
)
parser.add_argument(
    "--mode",
    type=str,
    default="combined",
    help="choose from timeseries_only, text_only, combined",
)
parser.add_argument("--qwen_model", type=str,
                    default="Qwen/Qwen3-VL-4B-Instruct",
                    help="Specify Qwen3-VL model variant")
parser.add_argument("--image_dir", type=str, default=None,
                    help="Folder containing images. If provided, images will be used.")
args = parser.parse_args()

directory_path = Path(args.dataset_folder)

data_list = []

from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image
processor = AutoProcessor.from_pretrained(args.qwen_model, trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    args.qwen_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# Loop through all JSON files in the directory
for json_file in directory_path.glob("*.json"):
    with open(json_file, 'r') as file:
        data = json.load(file)
        if isinstance(data.get('trend').get('output_bin_label'), str) is False:
            continue
        
        extracted_data = {
            "filename": json_file.name,
            "index": int(json_file.name.split('_')[0]),
            "input_timestamps": data.get("input_timestamps"),
            "input_window": data.get("input_window"),
            "output_timestamps": data.get("output_timestamps"),
            "output_window": data.get("output_window"),
            "percentage_change": data.get('trend').get("output_percentage_change"),
            "bin_label": data.get('trend').get('output_bin_label'),
            "text": data.get("text").get("content"),
            "timestamp_ms": datetime.utcfromtimestamp(data.get("text").get("timestamp_ms", 0) / 1000) if "timestamp_ms" in data else None
        }
        data_list.append(extracted_data)


os.makedirs(Path(args.save_path).parent, exist_ok=True)
result_list = []
tot_samples = len(data_list)
print("Evaluating {} samples......".format(tot_samples))

for idx, sample in enumerate(tqdm(data_list, desc="Processing Classification", ncols=100)):
    datetime_list = [
        datetime.fromtimestamp(s).strftime('%Y-%m-%d %H:%M:%S') for s in sample['input_timestamps']
    ]
    
    text = sample['text']
    prices = sample['input_window']
    
    designed_prompt = finance_classification_metaprompt_generation(
        text=text,
        timestamps=datetime_list,
        prices=prices,
        mode=args.mode
    )
    try:
        messages = [{"role": "user", "content": []}]

        if args.image_dir:
            img_path = Path(args.image_dir) / (Path(sample["filename"]).stem + ".png")
            if img_path.exists():
                try:
                    image = Image.open(img_path).convert("RGB")
                    messages[0]["content"].append({"type": "image", "image": image})
                except Exception as _e:
                    tqdm.write(f"[warn] Failed to open image for {sample['filename']}: {img_path}. Using text-only.")
            else:
                tqdm.write(f"[warn] Paired image not found for {sample['filename']}: {img_path}. Using text-only.")

        messages[0]["content"].append({"type": "text", "text": designed_prompt})

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)

        # This task's prompt asks the model to reason step-by-step before the final
        # wrapped label, so it needs more headroom than the other tasks or generation
        # truncates mid-reasoning.
        outputs = model.generate(**inputs, max_new_tokens=768)

        start = inputs["input_ids"].shape[-1]
        answer = processor.decode(
            outputs[0][start:], skip_special_tokens=True
        ).strip()

        gt = sample['bin_label']
        predict = parse_cls_response(answer)
        res = {
            "cnt": len(result_list),
            "filename": sample["filename"], 
            "ground_truth": gt, 
            "predict": predict,
            "answer": answer
        }
        result_list.append(res)
        acc_5way = calculate_acc(result_list)
        acc_3way = calculate_acc(
            result_list, 
            regrouped_labels={
                "<-4%": 'negtive',
                "-2% ~ -4%": 'negtive',
                "-2% ~ +2%": 'neutral',
                "+2% ~ +4%": 'positive',
                ">+4%": 'positive'
                }
            )
        result_list[-1]["accumulated_acc_5way"] = acc_5way
        result_list[-1]["accumulated_acc_3way"] = acc_3way
        print("{}/{}: ground_truth: {}; predicted: {}.".format(idx, tot_samples, gt, predict))

    except Exception as e:
        # Handle the exception and print the error message
        print(f"An error occurred: {e}")
    
    if (idx +1) % 20 == 0:
        save_to_json(result_list, save_path=f"{args.save_path}/results.json")


final_acc_5way = result_list[-1]["accumulated_acc_5way"]
final_acc_3way = result_list[-1]["accumulated_acc_3way"]
print("Final results: 5-way-acc {:.4f}%, 3-way-acc {:.4f}%".format(final_acc_5way*100, final_acc_3way*100))


save_to_json(result_list, save_path=f"{args.save_path}/results.json")
print(f"Processing complete. Results saved to {args.save_path}/results.json")

