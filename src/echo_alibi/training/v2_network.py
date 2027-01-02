"""Standard v2 端侧双分支防伪网络。

输入包含原始波形和由外部前端计算的 log-mel 特征。网络结构保留多个中间阶段，
训练时用于教师特征蒸馏，部署时只保留共享编码器和两个判断头。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class BottleneckBlock(nn.Module):
    def __init__(self, channels: int, out: int, stride: int = 1, expansion: int = 2) -> None:
        super().__init__()
        hidden = max(channels, out) * expansion
        self.expand = nn.Conv1d(channels, hidden, 1, bias=False)
        self.depthwise = nn.Conv1d(hidden, hidden, 7, stride=stride, padding=3, groups=hidden, bias=False)
        self.project = nn.Conv1d(hidden, out, 1, bias=False)
        self.norm = nn.BatchNorm1d(out)
        self.skip = nn.Conv1d(channels, out, 1, stride=stride, bias=False) if channels != out or stride != 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.expand(x))
        y = self.depthwise(y)
        y = self.norm(self.project(y))
        return F.silu(y + self.skip(x))


class TemporalBranch(nn.Module):
    def __init__(self, channels: int, input_channels: int, strides: tuple[int, ...]) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, channels[0], 9, stride=strides[0], padding=4, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.SiLU(),
        )
        blocks = []
        current = channels[0]
        for index, out in enumerate(channels[1:]):
            stride = strides[index + 1] if index + 1 < len(strides) else 1
            blocks.append(BottleneckBlock(current, out, stride=stride))
            current = out
        blocks.append(BottleneckBlock(current, current))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        middle = None
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == max(0, len(self.blocks) // 2 - 1):
                middle = x
        return x, middle if middle is not None else x


class AttentionPool(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=-1)
        return torch.cat([(x * weights).sum(-1), x.amax(-1)], dim=1)


class Head(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(384, 96),
            nn.SiLU(),
            nn.Linear(96, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StandardV2(nn.Module):
    def __init__(self, width: int = 320, mel_bins: int = 64) -> None:
        super().__init__()
        raw_channels = (64, 128, 192, width)
        mel_channels = (64, 128, 192, width)
        self.raw = TemporalBranch(raw_channels, 1, (5, 4, 2, 2))
        self.mel = TemporalBranch(mel_channels, mel_bins, (2, 2, 2, 1))
        self.raw_pool = AttentionPool(width)
        self.mel_pool = AttentionPool(width)
        pooled = width * 4
        self.fusion = nn.Sequential(
            nn.Linear(pooled, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
        )
        self.synthetic = Head(512)
        self.played = Head(512)

    def forward_features(self, wave: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw, raw_middle = self.raw(wave.unsqueeze(1))
        spectral, mel_middle = self.mel(mel)
        embedding = self.fusion(torch.cat([self.raw_pool(raw), self.mel_pool(spectral)], dim=1))
        middle = torch.cat([raw_middle.mean(-1), mel_middle.mean(-1)], dim=1)
        return embedding, middle, torch.cat([raw.mean(-1), spectral.mean(-1)], dim=1)

    def forward(self, wave: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, _, _ = self.forward_features(wave, mel)
        return self.synthetic(embedding), self.played(embedding)


def risk(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, 0] - logits[:, 1]


def save(model: StandardV2, path: str | Path) -> None:
    torch.save({name: value.half() if value.is_floating_point() else value
                for name, value in model.state_dict().items()}, path)


def load(path: str | Path, width: int = 320) -> StandardV2:
    model = StandardV2(width)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in state.items()})
    return model
