"""用完整固定检验集评估 Standard v2，并在独立验证语音上定风险阈值。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from echo_alibi.audio import BadAudio, prepare
from echo_alibi.metrics import auc, eer
from echo_alibi.training.feed import Recipe, batches
from echo_alibi.training.pools import decode
from echo_alibi.training.pretrained_student import load_student as load, risk
from echo_alibi.training.v2_train import log_mel
from echo_alibi.training.width_student import WidthStudent


def score_batch(model, waves: list[np.ndarray], device: torch.device) -> np.ndarray:
    size = max(16_000, min(max(wave.size for wave in waves), 4 * 16_000))
    data = np.stack([np.resize(wave, size) for wave in waves]).astype(np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        tensor = torch.from_numpy(data).to(device)
        mel = log_mel(tensor.float()).to(tensor.dtype)
        fake, replay = model(tensor)
    return np.stack([risk(fake).float().cpu().numpy(), risk(replay).float().cpu().numpy()], axis=1)


def calibration(model, device: torch.device, count: int, workers: int) -> dict:
    rows = []
    for wave, synthetic, played in batches(Recipe("val", batch=16, seed=17), range(count), workers=workers):
        scores = score_batch(model, list(wave), device)
        rows.append(np.column_stack([scores, synthetic, played]))
    data = np.concatenate(rows)
    live = data[(data[:, 2] == 0) & (data[:, 3] == 0)]
    thresholds = {"synthetic": float(np.quantile(live[:, 0], 0.975)),
                  "replay": float(np.quantile(live[:, 1], 0.975))}
    flagged = (live[:, 0] >= thresholds["synthetic"]) | (live[:, 1] >= thresholds["replay"])
    return {"thresholds": thresholds, "calibration_samples": int(len(live)),
            "calibration_bpc": float(flagged.mean()), "data": data}


def evaluate_trial(model, device: torch.device, path: Path, batch_size: int = 16) -> pd.DataFrame:
    table = pd.read_parquet(path)
    results: dict[int, tuple[float, float]] = {}
    rows = list(table.itertuples(index=True))
    for start in range(0, len(rows), 256):
        part = rows[start:start + 256]
        groups: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        for row in part:
            if row.rejected:
                continue
            try:
                wave = prepare(*decode(row.data)).wave
            except BadAudio:
                continue
            size = max(16_000, min(4 * 16_000, (wave.size // 1_600) * 1_600))
            groups[size].append((row.Index, wave))
        for group in groups.values():
            for offset in range(0, len(group), batch_size):
                item = group[offset:offset + batch_size]
                scores = score_batch(model, [wave for _, wave in item], device)
                results.update({index: tuple(value) for (index, _), value in zip(item, scores)})
    output = table.copy()
    output["risk_synthetic"] = [results.get(index, (np.nan, np.nan))[0] for index in output.index]
    output["risk_replay"] = [results.get(index, (np.nan, np.nan))[1] for index in output.index]
    return output


def summarize(scores: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    scores = scores.copy()
    scores["flagged"] = ((scores["risk_synthetic"] >= thresholds["synthetic"]) |
                          (scores["risk_replay"] >= thresholds["replay"]))
    rows = []
    for (case, condition, synthetic, played), part in scores.groupby(["case", "condition", "synthetic", "played"]):
        rows.append({"case": case, "condition": condition, "synthetic": int(synthetic), "played": int(played),
                     "n": int(len(part)), "caught": int(part["flagged"].sum()),
                     "rate": float(part["flagged"].mean())})
    return pd.DataFrame(rows).sort_values(["case", "condition", "synthetic", "played"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--width", type=int, help="宽度学生的隐藏维度；不传则评估原有 XLS-R 学生")
    parser.add_argument("--preset", choices=["wav2vec2_base", "xlsr_prefix"], default="xlsr_prefix")
    parser.add_argument("--trial", type=Path, default=Path("models/public/trial.parquet"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v2_full_trial"))
    parser.add_argument("--calibration-count", type=int, default=80)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (WidthStudent.load(args.checkpoint, args.width, args.layers, args.preset) if args.width
             else load(args.checkpoint, args.layers)).to(device).eval()
    calibration_result = calibration(model, device, args.calibration_count, 4)
    scores = evaluate_trial(model, device, args.trial)
    summary = summarize(scores, calibration_result["thresholds"])
    scores.to_parquet(args.out / "scores.parquet", index=False)
    summary.to_csv(args.out / "summary.csv", index=False, encoding="utf-8-sig")
    calibration_result["data"] = None
    (args.out / "calibration.json").write_text(json.dumps(calibration_result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"thresholds": calibration_result["thresholds"],
                      "calibration_bpc": calibration_result["calibration_bpc"],
                      "samples": len(scores)}, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.1%}"))


if __name__ == "__main__":
    main()
