import argparse
from pathlib import Path
import json
from datetime import datetime
import sys
sys.path.append("../..")
import os
from tqdm import tqdm
from meta_prompt import  temperature_indicator_metaprompt_generation, decode_temperature_indicator
from evaluation.utils import (
    save_to_json, get_temperature_diff_max_min
)
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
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
parser.add_argument("--in_days", type=int, default=7, help="Input days")
parser.add_argument("--out_days", type=int, default=1, help="Output days")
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
        
        extracted_data = {
            "filename": json_file.name,
            "input_window": data.get("input_window"),
            "output_window": data.get("output_window"),
            "text": data.get("text"),
            "input_timestamps": data.get("input_timestamps"),
        }
        data_list.append(extracted_data)


os.makedirs(Path(args.save_path).parent, exist_ok=True)
result_list = []
tot_samples = len(data_list)
print("Evaluating {} samples......".format(tot_samples))
metric_dict = {"diff": {"mse": [], "mae": []},
               "max": {"mse": [], "mae": []},
               "min": {"mse": [], "mae": []}}
for idx, sample in enumerate(tqdm(data_list, desc="Processing Weather Indicator Prediction", ncols=100)):
    filename = sample["filename"]
    output_ts = sample["output_window"]
    
    designed_prompt = temperature_indicator_metaprompt_generation(
        text=sample["text"],
        past_temperatures=sample["input_window"],
        start_datetime=sample["input_timestamps"][0],
        end_datetime=sample["input_timestamps"][-1],
        granularity="hourly",
        past_days=args.in_days,
        mode=args.mode)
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

        gt = get_temperature_diff_max_min(sample["output_window"])
        output = decode_temperature_indicator(answer)
        prediction = {
            "max": output[0],
            "min": output[1],
            "diff": output[2]
        }
        res = {
            "cnt": len(result_list),
            "filename": sample["filename"], 
            "ground_truth": gt, 
            "predict": prediction,
            "answer": answer
        }
        result_list.append(res)
        print("{}/{}: ground_truth: {}; predicted: {}.".format(idx, tot_samples, gt, prediction))
        
        metric_dict["diff"]["mse"].append(mean_squared_error([gt["diff"]], [prediction["diff"]]))
        metric_dict["diff"]["mae"].append(mean_absolute_error([gt["diff"]], [prediction["diff"]]))
        metric_dict["max"]["mse"].append(mean_squared_error([gt["max"]], [prediction["max"]]))
        metric_dict["max"]["mae"].append(mean_absolute_error([gt["max"]], [prediction["max"]]))
        metric_dict["min"]["mse"].append(mean_squared_error([gt["min"]], [prediction["min"]]))
        metric_dict["min"]["mae"].append(mean_absolute_error([gt["min"]], [prediction["min"]]))
    except Exception as e:
        # Handle the exception and print the error message
        print(f"An error occurred: {e}")
    
    if (idx +1) % 20 == 0:
        save_to_json(result_list, save_path=f"{args.save_path}/results.json")


summary_dict = {}
for key in metric_dict.keys():
    summary_dict[key] = {
        "mse": np.mean(metric_dict[key]["mse"]),
        "mae": np.mean(metric_dict[key]["mae"])
    }


save_to_json(result_list, save_path=f"{args.save_path}/results.json")
save_to_json(summary_dict, save_path=f"{args.save_path}/summary.json")
print(f"Processing complete. Results saved to {args.save_path}/summary.json")

