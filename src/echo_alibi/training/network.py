"""一个共享的编码器，两个判断：是不是合成的，是不是音箱放出来的。

编码器和合成判断从 Spectra-AASIST 的公开权重开始训练。图注意力部分的结构来自 AASIST（NAVER，MIT 许可），
层的命名和公开权重一致，方便直接装载。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

LAYERS = 24
WIDTH = 1024
PREEMPHASIS = 0.97


def _weight(*size: int) -> nn.Parameter:
    return nn.Parameter(nn.init.xavier_normal_(torch.empty(*size)))


def _normalise(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    return bn(x.reshape(-1, x.shape[-1])).view(x.shape)


class _Attention(nn.Module):
    """同类节点之间的图注意力。"""

    def __init__(self, size: int, out: int, temperature: float) -> None:
        super().__init__()
        self.att_proj, self.att_weight = nn.Linear(size, out), _weight(out, 1)
        self.proj_with_att, self.proj_without_att = nn.Linear(size, out), nn.Linear(size, out)
        self.bn, self.temperature = nn.BatchNorm1d(out), temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, 0.2, self.training)
        score = torch.tanh(self.att_proj(x[:, :, None] * x[:, None])) @ self.att_weight
        weights = F.softmax(score / self.temperature, dim=-2).squeeze(-1)
        return F.selu(_normalise(self.bn, self.proj_with_att(weights @ x) + self.proj_without_att(x)))


class _MixedAttention(nn.Module):
    """时间节点和频谱节点之间的图注意力，外加一个汇总节点。"""

    def __init__(self, size: int, out: int, temperature: float) -> None:
        super().__init__()
        self.proj_type1, self.proj_type2 = nn.Linear(size, size), nn.Linear(size, size)
        self.att_proj, self.att_projM = nn.Linear(size, out), nn.Linear(size, out)
        self.proj_with_att, self.proj_without_att = nn.Linear(size, out), nn.Linear(size, out)
        self.proj_with_attM, self.proj_without_attM = nn.Linear(size, out), nn.Linear(size, out)
        self.att_weight11, self.att_weight22 = _weight(out, 1), _weight(out, 1)
        self.att_weight12, self.att_weightM = _weight(out, 1), _weight(out, 1)
        self.bn, self.temperature = nn.BatchNorm1d(out), temperature

    def forward(self, first, second, master):
        split = first.shape[1]
        x = F.dropout(torch.cat([self.proj_type1(first), self.proj_type2(second)], dim=1), 0.2, self.training)
        pair = torch.tanh(self.att_proj(x[:, :, None] * x[:, None]))
        top = torch.cat([pair[:, :split, :split] @ self.att_weight11, pair[:, :split, split:] @ self.att_weight12], dim=2)
        low = torch.cat([pair[:, split:, :split] @ self.att_weight12, pair[:, split:, split:] @ self.att_weight22], dim=2)
        weights = F.softmax(torch.cat([top, low], dim=1) / self.temperature, dim=-2).squeeze(-1)
        focus = F.softmax(torch.tanh(self.att_projM(x * master)) @ self.att_weightM / self.temperature, dim=-2)
        master = self.proj_with_attM(focus.transpose(1, 2) @ x) + self.proj_without_attM(master)
        x = _normalise(self.bn, self.proj_with_att(weights @ x) + self.proj_without_att(x))
        return x[:, :split], x[:, split:], master


class _Pool(nn.Module):
    """按得分保留一半节点。"""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = torch.sigmoid(self.proj(F.dropout(x, 0.3, self.training)))
        kept = torch.topk(score, max(x.shape[1] // 2, 1), dim=1).indices
        return torch.gather(x * score, 1, kept.expand(-1, -1, x.shape[2]))


class _Residual(nn.Module):
    def __init__(self, size: int, out: int, first: bool = False) -> None:
        super().__init__()
        if not first:
            self.bn1 = nn.BatchNorm2d(size)
        self.conv1 = nn.Conv2d(size, out, (2, 3), padding=(1, 1))
        self.bn2, self.conv2 = nn.BatchNorm2d(out), nn.Conv2d(out, out, (2, 3), padding=(0, 1))
        if size != out:
            self.conv_downsample = nn.Conv2d(size, out, (1, 3), padding=(0, 1))
        self.first, self.resize = first, size != out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x if self.first else F.selu(self.bn1(x)))
        return self.conv2(F.selu(self.bn2(y))) + (self.conv_downsample(x) if self.resize else x)


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first_bn, self.first_bn1 = nn.BatchNorm2d(1), nn.BatchNorm2d(64)
        sizes = [(1, 32), (32, 32), (32, 64), (64, 64), (64, 64), (64, 64)]
        self.enc = nn.Sequential(*(nn.Sequential(_Residual(*size, first=index == 0))
                                   for index, size in enumerate(sizes)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(x.transpose(1, 2)[:, None].abs(), 3)
        return F.selu(self.first_bn1(self.enc(F.selu(self.first_bn(x)))))


class _Branch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.master = nn.Parameter(torch.randn(1, 1, 64))
        self.HtrgGAT_layer_ST1, self.HtrgGAT_layer_ST2 = _MixedAttention(64, 32, 100.0), _MixedAttention(32, 32, 100.0)
        self.pool_hS, self.pool_hT = _Pool(32), _Pool(32)

    def forward(self, time, spectrum):
        time, spectrum, master = self.HtrgGAT_layer_ST1(time, spectrum, self.master)
        time, spectrum = self.pool_hT(time), self.pool_hS(spectrum)
        more = self.HtrgGAT_layer_ST2(time, spectrum, master)
        return tuple(F.dropout(a + b, 0.2, self.training) for a, b in zip((time, spectrum, master), more))


class _Aasist(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = _Encoder()
        self.attention = nn.Sequential(nn.Conv2d(64, 128, 1), nn.SELU(), nn.BatchNorm2d(128), nn.Conv2d(128, 64, 1))
        self.pos_S, self.pos_T = nn.Parameter(torch.randn(1, 42, 64)), nn.Parameter(torch.randn(1, 400, 128))
        self.GAT_layer_S, self.GAT_layer_T = _Attention(64, 64, 2.0), _Attention(64, 64, 2.0)
        self.pool_S, self.pool_T = _Pool(64), _Pool(64)
        self.branch1, self.branch2, self.branch3, self.branch4 = (_Branch() for _ in range(4))
        self.out_layer = nn.Linear(160, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc(x + self.pos_T[:, : x.shape[1]])
        weights = self.attention(x)
        spectrum = (x * F.softmax(weights, dim=-1)).sum(-1).transpose(1, 2) + self.pos_S
        time = (x * F.softmax(weights, dim=-2)).sum(-2).transpose(1, 2)
        spectrum, time = self.pool_S(self.GAT_layer_S(spectrum)), self.pool_T(self.GAT_layer_T(time))
        branches = [branch(time, spectrum) for branch in (self.branch1, self.branch2, self.branch3, self.branch4)]
        time, spectrum, master = (torch.stack(parts).amax(0) for parts in zip(*branches))
        summary = torch.cat([time.abs().amax(1), time.mean(1), spectrum.abs().amax(1), spectrum.mean(1), master[:, 0]], 1)
        return self.out_layer(F.dropout(summary, 0.5, self.training))


class Head(nn.Module):
    """降到 128 维，再用图注意力判断。输出 (可疑, 正常) 两个得分。"""

    def __init__(self) -> None:
        super().__init__()
        self.bridge = nn.Sequential(nn.Linear(WIDTH, 128), nn.SELU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.Dropout(0.1))
        self.aasist = _Aasist()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.aasist(self.bridge(x))


class TwoHeads(nn.Module):
    """合成判断看编码器的最后一层；回放判断自己学习各层的权重，训练后主要用第 4 到 6 层。"""

    def __init__(self) -> None:
        super().__init__()
        from torchaudio.models import wav2vec2_xlsr_300m

        self.encoder = wav2vec2_xlsr_300m()
        self.synthetic, self.played = Head(), Head()
        self.layer_weights = nn.Parameter(torch.zeros(LAYERS))
        self.save_memory = False

    def forward(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """wave 是 (条数, 采样点) 的 16 kHz 语音。返回两组 (可疑, 正常) 得分。"""
        fake, play, *_ = self.forward_with_features(wave)
        return fake, play

    def forward_with_features(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回输出以及最后层、混合层和中间层的池化特征，供学生模型蒸馏。"""
        wave = torch.cat([wave[:, :1], wave[:, 1:] - PREEMPHASIS * wave[:, :-1]], dim=1)
        x, _ = self.encoder.feature_extractor(wave, None)
        stack = self.encoder.encoder.transformer
        x = stack._preprocess(self.encoder.encoder.feature_projection(x))
        mixed, weights = 0.0, torch.softmax(self.layer_weights, dim=0)
        middle = []
        for index, layer in enumerate(stack.layers):
            if self.save_memory and self.training:
                x = checkpoint(lambda value, block=layer: block(value)[0], x, use_reentrant=False)
            else:
                x = layer(x)[0]
            mixed = mixed + weights[index] * x
            if index in (3, 4, 5):
                middle.append(x)
        last = stack.layer_norm(x)
        with torch.autocast(wave.device.type, enabled=False):
            last, mixed = last.float(), F.layer_norm(mixed.float(), (WIDTH,))
            middle = torch.stack([value.float().mean(1) for value in middle]).mean(0)
            return (self.synthetic(last), self.played(mixed), last.mean(1), mixed.mean(1), middle)


def risk(logits: torch.Tensor) -> torch.Tensor:
    """越高越可疑。"""
    return logits[:, 0] - logits[:, 1]


def from_spectra(path: str | Path) -> TwoHeads:
    """装载 Spectra-AASIST 的公开权重；回放判断的网络从合成判断复制一份作为起点。"""
    from safetensors.torch import load_file

    model, state = TwoHeads(), {}
    for name, value in load_file(str(path)).items():
        if name.startswith("ssl_encoder.model."):
            name = name.removeprefix("ssl_encoder.model.")
            if name == "masked_spec_embed":
                continue
            part, _, rest = name.partition(".")
            name = {"feature_extractor": "encoder.feature_extractor.", "encoder": "encoder.encoder.transformer.",
                    "feature_projection": "encoder.encoder.feature_projection."}[part] + rest
            state[name] = value
        else:
            name = name.replace("bridge.mlp.", "bridge.")
            state[f"synthetic.{name}"] = value
            state[f"played.{name}"] = value.clone()
    lost, extra = model.load_state_dict(state, strict=False)
    if set(lost) != {"layer_weights"} or extra:
        raise RuntimeError(f"权重和网络对不上：缺 {lost[:5]}，多 {extra[:5]}")
    return model


def load(path: str | Path) -> TwoHeads:
    """读取训练好的权重。存的是半精度，用的时候还原。"""
    model = TwoHeads()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({name: value.float() if value.is_floating_point() else value for name, value in state.items()})
    return model
