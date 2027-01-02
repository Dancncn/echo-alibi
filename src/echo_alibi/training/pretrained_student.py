"""使用教师 XLS-R 编码器初始化的截断学生模型。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .network import Head, TwoHeads, load as load_full, risk


def _truncate(model: TwoHeads, layers: int) -> TwoHeads:
    transformer = model.encoder.encoder.transformer
    transformer.layers = nn.ModuleList(list(transformer.layers)[:layers])
    model.layer_weights = nn.Parameter(model.layer_weights[:layers].detach().clone())
    return model


def from_teacher(path: str | Path, layers: int = 16) -> TwoHeads:
    model = _truncate(load_full(path), layers)
    model.synthetic = Head()
    model.played = Head()
    return model


def load_student(path: str | Path, layers: int = 16) -> TwoHeads:
    model = _truncate(TwoHeads(), layers)
    model.synthetic = Head()
    model.played = Head()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in state.items()})
    return model


def from_student_checkpoint(path: str | Path, source_layers: int = 16, target_layers: int = 8) -> TwoHeads:
    model = _truncate(TwoHeads(), target_layers)
    model.synthetic = Head()
    model.played = Head()
    state = torch.load(path, map_location="cpu", weights_only=True)
    filtered = {}
    for name, value in state.items():
        if ".encoder.encoder.transformer.layers." in name:
            try:
                index = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            except (IndexError, ValueError):
                continue
            if index >= target_layers:
                continue
        if name == "layer_weights":
            value = value[:target_layers]
        if name.startswith("synthetic.") or name.startswith("played."):
            continue
        filtered[name] = value
    model.load_state_dict({name: value.float() if value.is_floating_point() else value
                           for name, value in filtered.items()}, strict=False)
    return model


def freeze_encoder(model: TwoHeads, train_last_layers: int = 4) -> None:
    for value in model.encoder.parameters():
        value.requires_grad_(False)
    layers = model.encoder.encoder.transformer.layers
    for layer in list(layers)[-train_last_layers:]:
        layer.requires_grad_(True)
    model.layer_weights.requires_grad_(True)


__all__ = ["from_teacher", "load_student", "freeze_encoder", "risk"]
