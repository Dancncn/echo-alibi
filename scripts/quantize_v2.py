"""对 Standard v2 双输入 ONNX 做静态 INT8 量化。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from echo_alibi.training.feed import Recipe, batches
from echo_alibi.training.v2_train import log_mel


class Calibration(CalibrationDataReader):
    def __init__(self, count: int, workers: int) -> None:
        self.rows = []
        for wave, _synthetic, _played in batches(
            Recipe("val", batch=1, lengths_s=(1.5, 1.5, 1.5), seed=19), range(count), workers=workers
        ):
            with torch.inference_mode():
                mel = log_mel(torch.from_numpy(wave)).numpy()
            self.rows.append({"wave": np.ascontiguousarray(wave, dtype=np.float32),
                              "mel": np.ascontiguousarray(mel, dtype=np.float32)})
        self.index = 0

    def get_next(self):
        if self.index >= len(self.rows):
            return None
        row = self.rows[self.index]
        self.index += 1
        return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.target.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(args.source),
        str(args.target),
        Calibration(args.count, args.workers),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )
    print(f"已生成 {args.target}，{args.target.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
