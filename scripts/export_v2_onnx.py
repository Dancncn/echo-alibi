"""导出 Standard v2 的双输入 ONNX 模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from echo_alibi.training.v2_network import load
from echo_alibi.training.v2_train import log_mel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=1.5)
    args = parser.parse_args()
    args.target.parent.mkdir(parents=True, exist_ok=True)
    model = load(args.checkpoint, args.width).eval()
    wave = torch.zeros(1, round(args.seconds * 16_000))
    mel = log_mel(wave)
    torch.onnx.export(
        model,
        (wave, mel),
        args.target,
        input_names=["wave", "mel"],
        output_names=["synthetic_logits", "replay_logits"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "wave": {0: "batch"},
            "mel": {0: "batch"},
            "synthetic_logits": {0: "batch"},
            "replay_logits": {0: "batch"},
        },
    )
    print(f"已生成 {args.target}，{args.target.stat().st_size / 1e6:.2f} MB，mel={tuple(mel.shape)}")


if __name__ == "__main__":
    main()
