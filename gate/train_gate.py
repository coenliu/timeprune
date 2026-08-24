import re, io, json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

from ablation import TriModalGateTime

CFG = dict(
    data_dir="../data/processed/weather/aligned_in7days_out1days",
    save_dir="./ckpt_mm_gate",
    K=24,
    batch_size=8,
    epochs=10,
    lr=5e-4,
    device="cuda" if torch.cuda.is_available() else "cpu",
    seed=42,
    img_size=224,
    in_dim=7,
    ablation_mode="full",
)

TS_FMT = "%Y-%m-%d %H:%M:%S"


def parse_event_window(text: str):
    m = re.search(
        r"between\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+and\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})",
        text or ""
    )
    if not m:
        return None, None
    try:
        s = datetime.strptime(m.group(1), TS_FMT)
        e = datetime.strptime(m.group(2), TS_FMT)
        return s, e
    except Exception:
        return None, None


def temporal_gridify(timestamps, values, K=24):
    ts = pd.to_datetime(timestamps)
    y = np.asarray(values, dtype=float)
    edges = np.linspace(0, len(ts), K + 1).astype(int)
    rows = []
    for i in range(K):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            row = {"mean": 0, "std": 0, "min": 0, "max": 0, "slope": 0, "n": 0}
            if rows:
                row = rows[-1].copy()
        else:
            seg_t, seg_y = ts[a:b], y[a:b]
            dt = (seg_t[-1] - seg_t[0]).total_seconds() or 1.0
            slope = (seg_y[-1] - seg_y[0]) / dt
            row = {
                "mean": float(np.mean(seg_y)), "std": float(np.std(seg_y)),
                "min": float(np.min(seg_y)), "max": float(np.max(seg_y)),
                "slope": float(slope), "n": int(len(seg_y))
            }
        row["rel_pos"] = float(i) / float(K)
        rows.append(row)
    return pd.DataFrame(rows)


def raw_bin_features(bin_df: pd.DataFrame):
    feats = []
    for r in bin_df.itertuples():
        feats.append([r.mean, r.std, r.min, r.max, r.slope, float(r.n), r.rel_pos])
    return np.asarray(feats, dtype=np.float32)


def map_time_to_bin_idx(timestamps, K, t):
    ts = pd.to_datetime(timestamps)
    n = len(ts)
    edges = np.linspace(0, n, K + 1).astype(int)
    i = int(np.clip(np.argmin(np.abs(ts - pd.Timestamp(t))), 0, n - 1))
    j = int(np.searchsorted(edges, i, side="right") - 1)
    return int(np.clip(j, 0, K - 1))


def render_fallback_plot(timestamps, values, K=24, W=800, H=400):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    plt.plot(values)
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class GateDataset(Dataset):
    def __init__(self, json_paths, K, mu, sigma, require_span=True):
        self.items = []
        self.K = K
        self.mu = mu
        self.sigma = sigma
        for p in json_paths:
            try:
                data = json.loads(Path(p).read_text())
                ts = data.get("input_timestamps")
                vals = data.get("input_window")
                text = data.get("text", "")
                if not ts or not vals:
                    continue

                s, e = parse_event_window(text)
                if require_span and (s is None or e is None):
                    continue

                bin_df = temporal_gridify(ts, vals, K)
                X = raw_bin_features(bin_df)  # [K, 7]
                X = (X - mu) / (sigma + 1e-6)

                if s and e:
                    b0, b1 = map_time_to_bin_idx(ts, K, s), map_time_to_bin_idx(ts, K, e)
                    b0, b1 = min(b0, b1), max(b0, b1)
                else:
                    b0, b1 = 0, K - 1

                y = np.zeros(K, np.float32)
                y[b0:b1 + 1] = 1.0

                png = Path(p).with_suffix(".png")
                img = Image.open(png).convert("RGB") if png.exists() else render_fallback_plot(ts, vals, K)

                self.items.append(dict(X=X, y=y, text=text, image=img))
            except Exception as e:
                print(f"Error loading {p}: {e}")

        print(f"Loaded {len(self.items)} samples.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        return it["X"], it["y"], it["text"], it["image"]


bce = nn.BCELoss()  # model applies sigmoid internally, so BCELoss (not BCEWithLogitsLoss)


def soft_iou_loss(scores, target):
    inter = (scores * target).sum(dim=1)
    union = scores.sum(dim=1) + target.sum(dim=1) - inter + 1e-6
    return (1 - inter / union).mean()


def tv1_loss(scores):
    return (scores[:, 1:] - scores[:, :-1]).abs().mean()


def main():
    cfg = CFG
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    all_json = sorted([str(p) for p in Path(cfg["data_dir"]).glob("*.json")])
    if not all_json:
        raise ValueError("No data found")

    feats = []
    keep_paths = []
    print("Computing global stats...")
    for p in all_json:
        d = json.loads(Path(p).read_text())
        ts, vals = d.get("input_timestamps"), d.get("input_window")
        if ts and vals:
            bin_df = temporal_gridify(ts, vals, cfg["K"])
            feats.append(raw_bin_features(bin_df))
            keep_paths.append(p)

    Xall = np.concatenate(feats, axis=0)  # [N*K, 7]
    mu = Xall.mean(0, keepdims=True)
    sigma = Xall.std(0, keepdims=True)
    print(f"Stats computed. Input dim: {Xall.shape[1]}")

    ds = GateDataset(keep_paths, cfg["K"], mu, sigma, require_span=True)

    def collate_fn(batch):
        X_list, y_list, texts, imgs = [], [], [], []
        for X, y, t, img in batch:
            X_list.append(torch.from_numpy(X).float())
            y_list.append(torch.from_numpy(y).float())
            texts.append(t)
            imgs.append(img)
        return torch.stack(X_list), torch.stack(y_list), texts, imgs

    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                     num_workers=4, collate_fn=collate_fn)

    model = TriModalGateTime(
        in_dim=cfg["in_dim"],
        d_model=128,
        n_heads=4,
        n_layers=2,
        ablation_mode=cfg["ablation_mode"],
    ).to(cfg["device"])

    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    Path(cfg["save_dir"]).mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    print("Start Training...")
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0
        steps = 0

        for X, y, texts, imgs in dl:
            X = X.to(cfg["device"])  # [B, K, 7]
            y = y.to(cfg["device"])  # [B, K]

            scores, _ = model(X, texts, imgs)

            l_bce = bce(scores, y)
            l_iou = soft_iou_loss(scores, y)
            l_tv = tv1_loss(scores)

            loss = l_bce + 0.5 * l_iou + 0.01 * l_tv

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            steps += 1

        avg_loss = epoch_loss / max(1, steps)
        print(f"[Epoch {ep}/{cfg['epochs']}] Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "model": model.state_dict(),
                "mu": mu,
                "sigma": sigma,
                "cfg": cfg,
            }, Path(cfg["save_dir"]) / "mm_gate_best.pt")
            print(f"  Saved best model to {cfg['save_dir']}")


if __name__ == "__main__":
    main()
