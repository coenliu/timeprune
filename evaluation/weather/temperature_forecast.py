import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
sys.path.append("../..")
from tqdm import tqdm
from meta_prompt import (
    temperature_forecast_metaprompt_generation,
    decode_temperature_forecast
)

from evaluation.utils import (
    save_to_json,
    plot_series
)
from sklearn.metrics import mean_absolute_error, mean_squared_error

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_folder", type=str, required=True, help="Dataset path")
parser.add_argument("--save_path", type=str, required=True, help="Results save path")
parser.add_argument("--mode", type=str, default="combined", help="choose from timeseries_only, text_only, combined")
parser.add_argument("--in_days", type=int, default=7, help="Input days")
parser.add_argument("--out_days", type=int, default=1, help="Output days")
parser.add_argument("--qwen_model", type=str,
                    default="Qwen/Qwen3-VL-4B-Instruct",
                    help="Specify Qwen3-VL model variant")
parser.add_argument("--image_dir", type=str, default=None,
                    help="Folder containing images. If provided, images will be used.")

args = parser.parse_args()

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

save_path = Path(args.save_path)
details_path = save_path / "output_details"
details_path.mkdir(parents=True, exist_ok=True)
visualizations_path = save_path / "visualizations"  
visualizations_path.mkdir(parents=True, exist_ok=True)
data_list = []
directory_path = Path(args.dataset_folder)
for json_file in directory_path.glob("*.json"):
    with open(json_file, "r") as file:
        data = json.load(file)
        extracted_data = {
            "filename": json_file.name,
            "input_window": data.get("input_window"),
            "output_window": data.get("output_window"),
            "text": data.get("text"),
            "input_timestamps": data.get("input_timestamps"),
        }
        data_list.append(extracted_data)


result_list = []
tot_samples = len(data_list)
print(f"Evaluating {tot_samples} samples...")

epoch_results = []
cumulative_mse, cumulative_mae, cumulative_rmse = [], [], []
for idx, sample in enumerate(tqdm(data_list, desc="Processing Weather Prediction", ncols=100)):
    try:
        filename = sample["filename"]
        output_ts = sample["output_window"]
        designed_prompt = temperature_forecast_metaprompt_generation(
            text=sample["text"],
            temperatures=sample["input_window"],
            start_datetime=sample["input_timestamps"][0],
            end_datetime=sample["input_timestamps"][-1],
            granularity="hourly",
            prediction_length=len(sample["output_window"]),
            mode=args.mode,
        )   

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

        predict_ts = decode_temperature_forecast(answer)
        predict_ts_orig = predict_ts
        predict_ts = np.interp(
            np.linspace(0, 1, len(output_ts)), np.linspace(0, 1, len(predict_ts)), predict_ts
        )
        
        res = {
            "filename": sample["filename"],
            "response": answer,
            "ground_truth": output_ts,
            "predict": predict_ts.tolist(),
        }
        result_list.append(res)
        
        save_to_json(res, details_path / sample["filename"])

        first_half = sample["input_window"]
        plot_series(sample["filename"], first_half, output_ts, predict_ts_orig, visualizations_path)
        
        MAE = mean_absolute_error(output_ts, predict_ts)
        MSE = mean_squared_error(output_ts, predict_ts)
        RMSE = np.sqrt(MSE)
        
        if MSE > 100:
            epoch_results.append({
                "filename": sample["filename"],
                "failed": True,
                "epoch": idx + 1,
                "mse": MSE,
                "mae": MAE,
                "rmse": RMSE
            })
            continue
        
        cumulative_mse.append(MSE)
        cumulative_mae.append(MAE)
        cumulative_rmse.append(RMSE)
        epoch_results.append({
            "filename": sample["filename"],
            "epoch": idx + 1,
            "mse": MSE,
            "mae": MAE,
            "rmse": RMSE,
            "mean_mse": np.mean(cumulative_mse),
            "mean_mae": np.mean(cumulative_mae),
            "mean_rmse": np.mean(cumulative_rmse),
        })
        save_to_json(epoch_results, f"{save_path}/epoch_results.json")
        print("{}/{}: mse: {:.4f}, mae: {:.4f}, rmse: {:.4f}".format(idx, tot_samples, MSE, MAE, RMSE))

    except Exception as e:
        print(f"Skipping {idx} due to error: {e}")


# Compute final statistics
summary = {
    "total_samples": len(result_list),
    "mse": np.mean(cumulative_mse),
    "mae": np.mean(cumulative_mae),
    "rmse": np.mean(cumulative_rmse)
}

save_to_json(summary, f"{save_path}/final_results.json")
print(f"Processing complete. Results saved to {save_path}/final_results.json")
