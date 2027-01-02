"""面向端侧的轻量双头防伪网络。

这个网络先用原始波形训练，保持和现有数据增强管线一致。它只保留卷积、归一化、
逐点非线性和注意力池化，后续更容易导出到 ONNX 并映射到端侧加速后端。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class DepthwiseBlock(nn.Module):
    def __init__(self, channels: int, out: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, 7, stride=stride, padding=3,
                                   groups=channels, bias=False)
        self.pointwise = nn.Conv1d(channels, out, 1, bias=False)
        self.norm = nn.BatchNorm1d(out)
        self.skip = nn.Conv1d(channels, out, 1, stride=stride, bias=False) if channels != out or stride != 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.pointwise(self.depthwise(x)))
        return F.silu(y + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, width: int = 192) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 25, stride=5, padding=12, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            DepthwiseBlock(32, 64, 4),
            DepthwiseBlock(64, 96, 4),
            DepthwiseBlock(96, 128, 2),
            DepthwiseBlock(128, width, 2),
            DepthwiseBlock(width, width),
            DepthwiseBlock(width, width),
        )
        self.score = nn.Conv1d(width, 1, 1)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(wave.unsqueeze(1)))
        weights = torch.softmax(self.score(x), dim=-1)
        mean = (x * weights).sum(-1)
        maximum = x.amax(-1)
        return torch.cat([mean, maximum], dim=1)


class Head(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LiteTwoHeads(nn.Module):
    """共享轻量编码器，分别输出合成风险和回放风险。"""

    def __init__(self, width: int = 192) -> None:
        super().__init__()
        self.encoder = Encoder(width)
        self.synthetic = Head(width * 2)
        self.played = Head(width * 2)

    def forward(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(wave)
        return self.synthetic(features), self.played(features)


def risk(logits: torch.Tensor) -> torch.Tensor:
    """分数越高表示越可疑。"""
    return logits[:, 0] - logits[:, 1]


def save(model: LiteTwoHeads, path: str | Path) -> None:
    torch.save({name: value.half() if value.is_floating_point() else value
                for name, value in model.state_dict().items()}, path)


def load(path: str | Path, width: int = 192) -> LiteTwoHeads:
    model = LiteTwoHeads(width)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in state.items()})
    return model
