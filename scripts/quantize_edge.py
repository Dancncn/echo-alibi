"""把固定 1.5 秒输入的轻量 ONNX 模型做静态 INT8 量化。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from echo_alibi.training.feed import Recipe, batches


class SpeechCalibrationData(CalibrationDataReader):
    def __init__(self, count: int, workers: int) -> None:
        self._rows = []
        for wave, _synthetic, _played in batches(
            Recipe("val", batch=1, lengths_s=(1.5, 1.5, 1.5), seed=19), range(count), workers=workers
        ):
            self._rows.append({"wave": np.ascontiguousarray(wave, dtype=np.float32)})
        self._index = 0

    def get_next(self):
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row


def main() -> None:
    parser = argparse.ArgumentParser(description="量化端侧 ONNX 模型")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.target.parent.mkdir(parents=True, exist_ok=True)
    reader = SpeechCalibrationData(args.count, args.workers)
    quantize_static(
        str(args.source),
        str(args.target),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )
    print(f"已生成 {args.target}，{args.target.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
