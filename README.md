# TimePrune

Code for **TimePrune: Budgeted Temporal Pruning for Efficient Multimodal Time Series
Analysis**.

## Structure

```
gate/                       Trimodal Budgeted Network (the selector)
  ablation.py                  model definition (TriModalGateTime + encoders)
  train_gate.py                training script (temporal binning, pseudo-labels,
                                dataset, loss, training loop)

evaluation/                 downstream task evaluation harness
  utils.py                      shared scoring/plotting utilities
  weather/
    meta_prompt.py               prompt construction + answer parsing for all weather tasks
    temperature_forecast.py      forecasting task runner
    trend_classification.py      trend prediction task runner
    indicator_prediction.py      next-day max/min/diff task runner
    mcqa.py                      multiple-choice QA task runner
  finance/
    meta_prompt.py               prompt construction + answer parsing for all finance tasks
    value_prediction.py          forecasting task runner
    trend_classification.py      trend prediction task runner
    correlation_prediction.py    news-stock correlation task runner
    mcqa.py                      multiple-choice QA task runner
```

## Usage

Train the gate (expects data under `../data/processed/<domain>/...`, see
`gate/train_gate.py`'s `CFG`):

```bash
cd gate
python train_gate.py
```

Run a downstream evaluation task, e.g. weather forecasting:

```bash
cd evaluation/weather
python temperature_forecast.py --dataset_folder <path> --save_path <path> \
    --qwen_model Qwen/Qwen3-VL-8B-Instruct --image_dir <path>
```

All weather and finance task runners call an open-weight VLM backbone directly
(Qwen3-VL, via `--qwen_model`); pass `--image_dir` to attach the paired plot image,
otherwise the prompt is text-only.

## Citation

If you find this code useful for your research, we would be grateful if you could cite our paper:

```bibtex
@inproceedings{timeprune2026,
  title     = {TimePrune: Budgeted Temporal Pruning for Efficient Multimodal Time Series Analysis},
  author    = {Liu, Chenghao and Liu, Qian and Mahanti, Aniket and Han, Jindong and Li, Min and Fan, Wei},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026}
}
```
