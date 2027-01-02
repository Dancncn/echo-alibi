"""保留教师 XLS-R 前若干层的质量优先学生模型。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .network import TwoHeads, load as load_full, risk


def _truncate(model: TwoHeads, layers: int) -> TwoHeads:
    if not 1 <= layers <= 24:
        raise ValueError("layers 必须在 1 到 24 之间")
    transformer = model.encoder.encoder.transformer
    transformer.layers = nn.ModuleList(list(transformer.layers)[:layers])
    model.layer_weights = nn.Parameter(model.layer_weights[:layers].detach().clone())
    return model


def from_teacher(path: str | Path, layers: int = 8) -> TwoHeads:
    return _truncate(load_full(path), layers)


def load_truncated(path: str | Path, layers: int = 8) -> TwoHeads:
    model = _truncate(TwoHeads(), layers)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in state.items()})
    return model


__all__ = ["from_teacher", "load_truncated", "risk"]
