import argparse
from pathlib import Path
import json
from datetime import datetime
import sys
from tqdm import tqdm
sys.path.append("../..")
import os
from meta_prompt import  weather_mcqa_metaprompt_generation
from evaluation.utils import (
    save_to_json,
    calculate_mcqa_acc
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset_folder", type=str, default="", help=""
)
parser.add_argument(
    "--save_path", type=str, default="out-sampled", help=""
)
parser.add_argument("--setting", type=str, default="long", help="weather_mcqa")
parser.add_argument("--qwen_model", type=str,
                    default="Qwen/Qwen3-VL-4B-Instruct",
                    help="Specify Qwen3-VL model variant")
parser.add_argument("--image_dir", type=str, default=None,
                    help="Folder containing images. If provided, images will be used.")

args = parser.parse_args()
args.in_days = 14 if args.setting == "long" else 7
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
        
        extracted_data = {
            "filename": json_file.name,
            "input_window": data.get("input_window"),
            "text": data.get("text"),
            "input_timestamps": data.get("input_timestamps"),
            "question": data.get("question"),
            "answer": data.get("answer")
        }
        data_list.append(extracted_data)


os.makedirs(Path(args.save_path).parent, exist_ok=True)
result_list = []
tot_samples = len(data_list)
print("Evaluating {} samples......".format(tot_samples))

for idx, sample in enumerate(tqdm(data_list, desc="Processing Weather MCQA", ncols=100)):
    filename = sample["filename"]
    
    designed_prompt = weather_mcqa_metaprompt_generation(
        past_days=args.in_days,
        start_datetime=sample["input_timestamps"][0],
        end_datetime=sample["input_timestamps"][-1],
        past_temperatures=sample["input_window"],
        news=sample["text"],
        question=sample["question"]
    )
    try:
        # Build the chat message, optionally with an image
        messages = [{"role": "user", "content": []}]

        if args.image_dir:
            img_path = Path(args.image_dir) / (Path(filename).stem + ".png")
            if img_path.exists():
                try:
                    image = Image.open(img_path).convert("RGB")
                    messages[0]["content"].append({"type": "image", "image": image})
                except Exception as _e:
                    tqdm.write(f"[warn] Failed to open image for {filename}: {img_path}. Using text-only.")
            else:
                tqdm.write(f"[warn] Paired image not found for {filename}: {img_path}. Using text-only.")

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
            "question": sample["question"],
            "ground_truth": sample["answer"], 
            "predict": answer,
        }
        result_list.append(res)

    except Exception as e:
        # Handle the exception and print the error message
        print(f"An error occurred: {e}")
    
    if (idx +1) % 20 == 0:
        save_to_json(result_list, save_path=f"{args.save_path}/results.json")


save_to_json(result_list, save_path=f"{args.save_path}/results.json")
accuracy = calculate_mcqa_acc(result_list)
print(f"Accuracy: {accuracy}%")
print(f"Processing complete. Results saved to {args.save_path}/results.json")


