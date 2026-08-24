import argparse
from pathlib import Path
import json
from datetime import datetime
import sys
sys.path.append("../..")
from tqdm import tqdm
import os
from meta_prompt import finance_correlation_metaprompt_generation
from evaluation.utils import (
    save_to_json,
    calculate_correlation_acc
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset_folder", type=str, default="")
parser.add_argument(
    "--save_path", type=str, default="")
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
        sticker = json_file.name.split('_')[1].split('.')[0]
        extracted_data = {
            "filename": json_file.name,
            "sticker": sticker,
            "index": int(json_file.name.split('_')[0]),
            "input_timestamps": data.get("input_timestamps"),
            "input_window": data.get("input_window"),
            "output_timestamps": data.get("output_timestamps"),
            "output_window": data.get("output_window"),
            "correlation": data.get('news_price_correlation'),
            "text": data.get("text"),
            "published_utc": data.get("published_utc")
        }
        data_list.append(extracted_data)


setting = "long" if args.dataset_folder == "../../data/processed/finance/QAlong" else "short"
os.makedirs(Path(args.save_path).parent, exist_ok=True)

result_list = []
tot_samples = len(data_list)
print("Evaluating {} samples......".format(tot_samples))

for idx, sample in enumerate(tqdm(data_list, desc="Processing Correlation", ncols=100)):
    designed_prompt = finance_correlation_metaprompt_generation(
        setting=setting,
        sticker=sample["sticker"],
        time1=datetime.fromtimestamp(sample["input_timestamps"][0]),
        time2=datetime.fromtimestamp(sample["input_timestamps"][-1]),
        in_price=sample["input_window"],
        news=sample["text"],
        time_news=sample["published_utc"]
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

        outputs = model.generate(**inputs, max_new_tokens=256)

        start = inputs["input_ids"].shape[-1]
        answer = processor.decode(
            outputs[0][start:], skip_special_tokens=True
        ).strip()

        res = {
            "cnt": len(result_list),
            "filename": sample["filename"], 
            "ground_truth": sample["correlation"], 
            "predict": answer,
        }
        result_list.append(res)


    except Exception as e:
        print(f"An error occurred: {e}")
    
    if (idx +1) % 20 == 0:
        save_to_json(result_list, save_path=f"{args.save_path}/results.json")

 
save_to_json(result_list, save_path=f"{args.save_path}/results.json")
metric_results = calculate_correlation_acc(result_list)
metric_results["model"] = args.qwen_model
save_to_json(metric_results, save_path=f"{args.save_path}/final_results.json")
print(f"Processing complete. Results saved to {args.save_path}/final_results.json")


