"""宽度压缩的 XLS-R 学生模型。

这个模块不是把 XLS-R 换成随机卷积网络，而是保留 wav2vec2 的预训练前端、
Transformer 的时序建模形式和两个独立的防伪头，只把隐藏维度、层数和注意力头数
缩小。这样训练时可以从已有的 16 层质量学生模型蒸馏，部署时不需要携带教师模型。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchaudio.models.wav2vec2.model import wav2vec2_model

from .network import PREEMPHASIS, _Aasist


def _copy_prefix(target: torch.Tensor, source: torch.Tensor) -> None:
    """把兼容参数的前缀复制到目标张量，剩余部分保持初始化值。"""

    if target.ndim != source.ndim:
        raise ValueError(f"张量维度不一致：{tuple(target.shape)} <- {tuple(source.shape)}")
    slices = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, source.shape))
    target[slices].copy_(source[slices])


def _copy_positional_conv(target: nn.Module, source: nn.Module) -> None:
    """复制 XLS-R 的分组位置卷积，兼容不同隐藏宽度。"""

    with torch.no_grad():
        _copy_prefix(target.conv.bias, source.conv.bias)
        # weight_norm 的两个参数分别是 g 和 v。输出通道按组排列，输入通道
        # 需要按每个组的局部宽度截取，而不是简单地从二维张量左上角裁剪。
        target_v = target.conv.parametrizations.weight.original1
        source_v = source.conv.parametrizations.weight.original1
        groups = target_v.shape[0]
        target_per_group = target_v.shape[1]
        source_per_group = source_v.shape[1]
        output = min(target_v.shape[0], source_v.shape[0])
        local = min(target_per_group, source_per_group)
        target_v[:output, :local].copy_(source_v[:output, :local])
        target_g = target.conv.parametrizations.weight.original0
        source_g = source.conv.parametrizations.weight.original0
        _copy_prefix(target_g, source_g)


def _copy_encoder(target: nn.Module, source: nn.Module, layers: int) -> None:
    """以结构化前缀初始化窄学生的 wav2vec2 编码器。"""

    with torch.no_grad():
        for target_layer, source_layer in zip(target.feature_extractor.conv_layers,
                                              source.feature_extractor.conv_layers):
            for target_value, source_value in zip(target_layer.parameters(), source_layer.parameters()):
                _copy_prefix(target_value, source_value)

        for target_value, source_value in zip(target.encoder.feature_projection.parameters(),
                                              source.encoder.feature_projection.parameters()):
            _copy_prefix(target_value, source_value)

        _copy_positional_conv(target.encoder.transformer.pos_conv_embed,
                              source.encoder.transformer.pos_conv_embed)
        for name in ("weight", "bias"):
            _copy_prefix(getattr(target.encoder.transformer.layer_norm, name),
                         getattr(source.encoder.transformer.layer_norm, name))

        for target_layer, source_layer in zip(target.encoder.transformer.layers,
                                              source.encoder.transformer.layers[:layers]):
            for target_value, source_value in zip(target_layer.parameters(), source_layer.parameters()):
                _copy_prefix(target_value, source_value)


class CompactHead(nn.Module):
    """保留教师 AASIST 头，只把输入桥接层改成学生宽度。"""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.bridge = nn.Sequential(
            nn.Linear(width, 128),
            nn.SELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.Dropout(0.1),
        )
        self.aasist = _Aasist()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.aasist(self.bridge(x))


class WidthStudent(nn.Module):
    """窄宽度 XLS-R 学生，输出合成和回放两路 logits。"""

    def __init__(self, width: int = 768, layers: int = 12, heads: int = 12,
                 preset: str = "xlsr_prefix") -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width 必须能被 heads 整除")
        if not 1 <= layers <= 16:
            raise ValueError("layers 必须在 1 到 16 之间")
        if preset not in {"xlsr_prefix", "wav2vec2_base"}:
            raise ValueError("preset 必须是 xlsr_prefix 或 wav2vec2_base")
        self.width, self.layers, self.preset = width, layers, preset
        base = preset == "wav2vec2_base"
        self.encoder = wav2vec2_model(
            extractor_mode="group_norm" if base else "layer_norm",
            extractor_conv_layer_config=None,
            extractor_conv_bias=not base,
            encoder_embed_dim=width,
            encoder_projection_dropout=0.1 if base else 0.0,
            encoder_pos_conv_kernel=128,
            encoder_pos_conv_groups=16,
            encoder_num_layers=layers,
            encoder_num_heads=heads,
            encoder_attention_dropout=0.1 if base else 0.0,
            encoder_ff_interm_features=width * 4,
            encoder_ff_interm_dropout=0.0,
            encoder_dropout=0.1 if base else 0.0,
            encoder_layer_norm_first=True,
            encoder_layer_drop=0.0,
            aux_num_out=None,
        )
        self.synthetic, self.played = CompactHead(width), CompactHead(width)
        self.layer_weights = nn.Parameter(torch.zeros(layers))

    @classmethod
    def from_teacher(cls, teacher: nn.Module, width: int = 768, layers: int = 12) -> "WidthStudent":
        model = cls(width, layers, heads=width // 64, preset="xlsr_prefix")
        _copy_encoder(model.encoder, teacher.encoder, layers)
        model._copy_heads(teacher)
        return model

    @classmethod
    def from_base(cls, teacher: nn.Module, base: nn.Module, width: int = 768,
                  layers: int = 12) -> "WidthStudent":
        """使用独立的 wav2vec2-base 预训练编码器，避免任意裁剪 XLS-R 通道。"""

        model = cls(width, layers, heads=width // 64, preset="wav2vec2_base")
        model.encoder.load_state_dict(base.state_dict())
        model._copy_heads(teacher)
        return model

    def _copy_heads(self, teacher: nn.Module) -> None:
        with torch.no_grad():
            for target_head, source_head in ((self.synthetic, teacher.synthetic),
                                             (self.played, teacher.played)):
                _copy_prefix(target_head.bridge[0].weight, source_head.bridge[0].weight)
                _copy_prefix(target_head.bridge[0].bias, source_head.bridge[0].bias)
                target_head.bridge[3].load_state_dict(source_head.bridge[3].state_dict())
                target_head.aasist.load_state_dict(source_head.aasist.state_dict())


    @classmethod
    def load(cls, path: str | Path, width: int = 768, layers: int = 12,
             preset: str = "xlsr_prefix") -> "WidthStudent":
        model = cls(width, layers, heads=width // 64, preset=preset)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict({name: value.float() if value.is_floating_point() else value
                               for name, value in state.items()})
        return model

    def forward_with_features(self, wave: torch.Tensor):
        wave = torch.cat([wave[:, :1], wave[:, 1:] - PREEMPHASIS * wave[:, :-1]], dim=1)
        x, _ = self.encoder.feature_extractor(wave, None)
        stack = self.encoder.encoder.transformer
        x = stack._preprocess(self.encoder.encoder.feature_projection(x))
        mixed = 0.0
        weights = torch.softmax(self.layer_weights, dim=0)
        middle = []
        for index, layer in enumerate(stack.layers):
            x = layer(x)[0]
            mixed = mixed + weights[index] * x
            if index in (3, 4, 5):
                middle.append(x)
        last = stack.layer_norm(x)
        with torch.autocast(wave.device.type, enabled=False):
            last, mixed = last.float(), F.layer_norm(mixed.float(), (self.width,))
            middle = torch.stack([value.float().mean(1) for value in middle]).mean(0) if middle else mixed.mean(1)
            return (self.synthetic(last), self.played(mixed), last.mean(1), mixed.mean(1), middle)

    def forward(self, wave: torch.Tensor):
        fake, replay, *_ = self.forward_with_features(wave)
        return fake, replay


def save(model: WidthStudent, path: str | Path) -> None:
    torch.save({name: value.half() if value.is_floating_point() else value
                for name, value in model.state_dict().items()}, path)


__all__ = ["WidthStudent", "save"]
