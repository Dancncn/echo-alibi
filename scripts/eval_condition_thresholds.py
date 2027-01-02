"""比较清洁阈值和噪声条件阈值在固定检验集上的差异。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from echo_alibi.training.feed import Recipe, batches
from echo_alibi.training.pretrained_student import load_student, risk


def score_batch(model, waves: list[np.ndarray]) -> np.ndarray:
    size = max(16_000, min(max(wave.size for wave in waves), 64_000))
    data = np.stack([np.resize(wave, size) for wave in waves]).astype(np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(torch.from_numpy(data).cuda())
    return np.stack([risk(logits[0]).float().cpu().numpy(), risk(logits[1]).float().cpu().numpy()], axis=1)


def calibrate(model, condition: str, count: int) -> tuple[float, float, int]:
    rows = []
    for wave, synthetic, played in batches(Recipe("val", batch=16, seed=23, condition=condition), range(count), workers=4):
        scores = score_batch(model, list(wave))
        rows.append(np.column_stack([scores, synthetic, played]))
    data = np.concatenate(rows)
    live = data[(data[:, 2] == 0) & (data[:, 3] == 0)]
    return float(np.quantile(live[:, 0], 0.975)), float(np.quantile(live[:, 1], 0.975)), len(live)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scores", type=Path, default=Path("outputs/pretrained_noise_full_trial/scores.parquet"))
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    model = load_student(args.checkpoint, args.layers).cuda().eval()
    clean = calibrate(model, "random", args.count)
    noisy = calibrate(model, "noisy", args.count)
    print(f"clean synthetic={clean[0]:.4f} replay={clean[1]:.4f} live={clean[2]}")
    print(f"noisy synthetic={noisy[0]:.4f} replay={noisy[1]:.4f} live={noisy[2]}")
    table = pd.read_parquet(args.scores)
    noisy_condition = table["condition"].str.contains("噪声|降噪|车内实录", regex=True)
    threshold_synthetic = np.where(noisy_condition, noisy[0], clean[0])
    threshold_replay = np.where(noisy_condition, noisy[1], clean[1])
    table["flagged_conditioned"] = ((table["risk_synthetic"].to_numpy() >= threshold_synthetic) |
                                     (table["risk_replay"].to_numpy() >= threshold_replay))
    live = (table["synthetic"] == 0) & (table["played"] == 0)
    print(f"conditioned BPCER={table.loc[live, 'flagged_conditioned'].mean():.3%}")
    cases = {
        "本人直接": (table["case"] == "本人") & (table["synthetic"] == 1) & (table["condition"] == "文件"),
        "本人音箱": (table["case"] == "本人") & (table["synthetic"] == 1) & (table["condition"] == "音箱"),
        "本人音箱噪声": (table["case"] == "本人") & (table["synthetic"] == 1) & (table["condition"] == "音箱 + 车内噪声"),
        "CFAD直接": (table["case"] == "CFAD") & (table["synthetic"] == 1) & (table["condition"] == "文件"),
        "CFAD噪声": (table["case"] == "CFAD") & (table["synthetic"] == 1) & (table["condition"] == "车内噪声"),
    }
    for name, mask in cases.items():
        print(f"{name} n={int(mask.sum())} catch={table.loc[mask, 'flagged_conditioned'].mean():.3%}")


if __name__ == "__main__":
    main()
