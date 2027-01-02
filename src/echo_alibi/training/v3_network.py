"""任务分支版学生模型。

合成检测和回放检测共享前端，但使用独立的深层表示和分类头，避免回放任务主导共享特征。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .v2_network import AttentionPool, BottleneckBlock, TemporalBranch


class BranchTower(nn.Module):
    def __init__(self, input_size: int, hidden: int, output: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            BottleneckBlock(hidden, hidden),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output = nn.Linear(hidden, output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net[0](x)
        x = self.net[1](x)
        x = self.net[2](x)
        x = x.unsqueeze(-1)
        x = self.net[3](x)
        x = self.net[4](x).squeeze(-1)
        return self.output(x)


class Head(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StandardV3(nn.Module):
    def __init__(self, width: int = 512, mel_bins: int = 64) -> None:
        super().__init__()
        channels = (64, 128, 256, width)
        self.raw = TemporalBranch(channels, 1, (5, 4, 2, 2))
        self.mel = TemporalBranch(channels, mel_bins, (2, 2, 2, 1))
        self.raw_pool = AttentionPool(width)
        self.mel_pool = AttentionPool(width)
        shared = width * 4
        self.synthetic_tower = BranchTower(shared, 768, 512)
        self.replay_tower = BranchTower(shared, 512, 384)
        self.synthetic = Head(512)
        self.played = Head(384)

    def forward_features(self, wave: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw, _ = self.raw(wave.unsqueeze(1))
        spectral, _ = self.mel(mel)
        shared = torch.cat([self.raw_pool(raw), self.mel_pool(spectral)], dim=1)
        return self.synthetic_tower(shared), self.replay_tower(shared)

    def forward(self, wave: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        synthetic, replay = self.forward_features(wave, mel)
        return self.synthetic(synthetic), self.played(replay)


def risk(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, 0] - logits[:, 1]


def save(model: StandardV3, path: str | Path) -> None:
    torch.save({name: value.half() if value.is_floating_point() else value
                for name, value in model.state_dict().items()}, path)


def load(path: str | Path, width: int = 512) -> StandardV3:
    model = StandardV3(width)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in state.items()})
    return model
