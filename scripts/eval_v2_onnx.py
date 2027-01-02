"""在固定 1.5 秒验证语音上评估 Standard v2 ONNX。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from echo_alibi.metrics import eer
from echo_alibi.training.feed import Recipe, batches
from echo_alibi.training.v2_train import log_mel


def evaluate(path: Path, count: int, workers: int) -> dict[str, float]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rows = []
    for wave, synthetic, played in batches(Recipe("val", batch=16, lengths_s=(1.5, 1.5, 1.5), seed=1), range(count), workers=workers):
        with torch.inference_mode():
            mel = log_mel(torch.from_numpy(wave)).numpy()
        outputs = session.run(None, {"wave": np.ascontiguousarray(wave, dtype=np.float32),
                                    "mel": np.ascontiguousarray(mel, dtype=np.float32)})
        fake = outputs[0][:, 0] - outputs[0][:, 1]
        replay = outputs[1][:, 0] - outputs[1][:, 1]
        rows.append(np.stack([fake, replay, synthetic, played], axis=1))
    data = np.concatenate(rows)
    fake, replay, synthetic, played = data.T
    real = synthetic == 0
    pairs = {
        "合成": (fake, real, ~real),
        "合成，经音箱": (fake, real & (played == 1), ~real & (played == 1)),
        "回放": (replay, played == 0, played == 1),
        "回放，真人": (replay, real & (played == 0), real & (played == 1)),
    }
    return {name: float(eer(score[normal], score[attack])[0]) for name, (score, normal, attack) in pairs.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for path in args.models:
        result = evaluate(path, args.count, args.workers)
        print(path, "，".join(f"{name} {value:.1%}" for name, value in result.items()))


if __name__ == "__main__":
    main()
