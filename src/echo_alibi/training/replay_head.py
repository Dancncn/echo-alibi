"""开源回放检测头 lsvalov/voice-deepfake-replay-head（MIT）的推理，只作对照基线。

流程：4 秒窗口 → 冻结的 XLS-R 300M → 24 层加权求和 → AASIST → 两个得分。
回放风险 = “回放”得分 − “非回放”得分，越高越像音箱播放。它不是概率。
AASIST 结构按 DeepFense（Apache-2.0）和 clovaai/aasist（MIT）改写，只保留推理。
"""

from __future__ import annotations

import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import MODELS
from ..scorers import ModelMissing

WINDOW = 64_000  # 16 kHz 下 4 秒
BATCH = 16
ENCODER = MODELS / "candidates" / "xls-r-300m" / "pytorch_model.bin"
HEAD = MODELS / "candidates" / "replay-head" / "replay-head.pt"
CONV = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2


def fixed_window(wave: np.ndarray) -> np.ndarray:
    """取前 4 秒，不够就循环重复。不做均值方差归一化：权重里的统计量显示作者没做。"""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if not wave.size:
        raise ValueError("这段语音是空的，无法检测回放")
    return np.tile(wave, WINDOW // wave.size + 1)[:WINDOW]


class GraphAttention(nn.Module):
    """同一类节点之间的注意力。"""

    def __init__(self, size: int, out: int, temp: float) -> None:
        super().__init__()
        self.temp = temp
        self.att_proj = nn.Linear(size, out)
        self.att_weight = nn.Parameter(torch.empty(out, 1))
        self.proj_with_att, self.proj_without_att = nn.Linear(size, out), nn.Linear(size, out)
        self.bn = nn.BatchNorm1d(out)

    def forward(self, x):
        pairs = torch.tanh(self.att_proj(x[:, :, None] * x[:, None]))
        weight = F.softmax((pairs @ self.att_weight).squeeze(-1) / self.temp, dim=-1)
        x = self.proj_with_att(weight @ x) + self.proj_without_att(x)
        return F.selu(self.bn(x.transpose(1, 2)).transpose(1, 2))


class MixedAttention(nn.Module):
    """时间节点和频率节点之间的注意力，另带一个汇总节点。"""

    def __init__(self, size: int, out: int, temp: float) -> None:
        super().__init__()
        self.temp = temp
        self.proj_type1, self.proj_type2 = nn.Linear(size, size), nn.Linear(size, size)
        self.att_proj, self.att_projM = nn.Linear(size, out), nn.Linear(size, out)
        for name in ("att_weight11", "att_weight22", "att_weight12", "att_weightM"):
            setattr(self, name, nn.Parameter(torch.empty(out, 1)))
        self.proj_with_att, self.proj_without_att = nn.Linear(size, out), nn.Linear(size, out)
        self.proj_with_attM, self.proj_without_attM = nn.Linear(size, out), nn.Linear(size, out)
        self.bn = nn.BatchNorm1d(out)

    def forward(self, first, second, master):
        n = first.size(1)
        x = torch.cat([self.proj_type1(first), self.proj_type2(second)], dim=1)
        pairs = torch.tanh(self.att_proj(x[:, :, None] * x[:, None]))
        board = (pairs @ self.att_weight12).squeeze(-1)
        board[:, :n, :n] = (pairs[:, :n, :n] @ self.att_weight11).squeeze(-1)
        board[:, n:, n:] = (pairs[:, n:, n:] @ self.att_weight22).squeeze(-1)
        weight = F.softmax(board / self.temp, dim=-1)
        to_master = torch.tanh(self.att_projM(x * master)) @ self.att_weightM
        to_master = F.softmax(to_master / self.temp, dim=1).transpose(1, 2)
        master = self.proj_with_attM(to_master @ x) + self.proj_without_attM(master)
        x = self.proj_with_att(weight @ x) + self.proj_without_att(x)
        x = F.selu(self.bn(x.transpose(1, 2)).transpose(1, 2))
        return x[:, :n], x[:, n:], master


class GraphPool(nn.Module):
    """只留下得分最高的一部分节点。"""

    def __init__(self, keep: float, size: int) -> None:
        super().__init__()
        self.keep = keep
        self.proj = nn.Linear(size, 1)

    def forward(self, x):
        score = torch.sigmoid(self.proj(x))
        index = score.topk(max(int(x.size(1) * self.keep), 1), dim=1).indices
        return (x * score).gather(1, index.expand(-1, -1, x.size(2)))


class Residual(nn.Module):
    def __init__(self, size: int, out: int, first: bool = False) -> None:
        super().__init__()
        if not first:
            self.bn1 = nn.BatchNorm2d(size)  # 原版代码算了却没用上，留着只为对上权重
        self.conv1 = nn.Conv2d(size, out, (2, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(out)
        self.conv2 = nn.Conv2d(out, out, (2, 3), padding=(0, 1))
        self.conv_downsample = nn.Conv2d(size, out, (1, 3), padding=(0, 1)) if size != out else nn.Identity()

    def forward(self, x):
        return self.conv2(F.selu(self.bn2(self.conv1(x)))) + self.conv_downsample(x)


class Aasist(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.LL = nn.Linear(1024, 128)
        self.first_bn, self.first_bn1 = nn.BatchNorm2d(1), nn.BatchNorm2d(64)
        sizes = [(1, 32), (32, 32), (32, 64), (64, 64), (64, 64), (64, 64)]
        self.encoder = nn.Sequential(*(nn.Sequential(Residual(a, b, i == 0)) for i, (a, b) in enumerate(sizes)))
        self.attention = nn.Sequential(nn.Conv2d(64, 128, 1), nn.SELU(), nn.BatchNorm2d(128), nn.Conv2d(128, 64, 1))
        self.pos_S = nn.Parameter(torch.empty(1, 42, 64))
        self.master1, self.master2 = nn.Parameter(torch.empty(1, 1, 64)), nn.Parameter(torch.empty(1, 1, 64))
        self.GAT_layer_S, self.GAT_layer_T = GraphAttention(64, 64, 2.0), GraphAttention(64, 64, 2.0)
        self.pool_S, self.pool_T = GraphPool(0.5, 64), GraphPool(0.7, 64)
        for i in "12":
            setattr(self, f"HtrgGAT_layer_ST{i}1", MixedAttention(64, 32, 100.0))
            setattr(self, f"HtrgGAT_layer_ST{i}2", MixedAttention(32, 32, 100.0))
            setattr(self, f"pool_hS{i}", GraphPool(0.5, 32))
            setattr(self, f"pool_hT{i}", GraphPool(0.5, 32))

    def _branch(self, i: str, time, freq, master):
        time, freq, master = getattr(self, f"HtrgGAT_layer_ST{i}1")(time, freq, master)
        freq, time = getattr(self, f"pool_hS{i}")(freq), getattr(self, f"pool_hT{i}")(time)
        more = getattr(self, f"HtrgGAT_layer_ST{i}2")(time, freq, master)
        return time + more[0], freq + more[1], master + more[2]

    def forward(self, x):
        x = F.max_pool2d(self.LL(x).transpose(1, 2)[:, None], 3)
        x = F.selu(self.first_bn1(self.encoder(F.selu(self.first_bn(x)))))
        weight = self.attention(x)
        freq = (x * weight.softmax(-1)).sum(-1).transpose(1, 2) + self.pos_S
        time = (x * weight.softmax(-2)).sum(-2).transpose(1, 2)
        freq, time = self.pool_S(self.GAT_layer_S(freq)), self.pool_T(self.GAT_layer_T(time))
        pairs = zip(self._branch("1", time, freq, self.master1), self._branch("2", time, freq, self.master2))
        time, freq, master = (torch.maximum(a, b) for a, b in pairs)
        return torch.cat([time.abs().amax(1), time.mean(1), freq.abs().amax(1), freq.mean(1), master.squeeze(1)], 1)


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(24))
        self.backend, self.fc = Aasist(), nn.Linear(160, 2)

    def forward(self, layers):
        weight = self.layer_logits.softmax(0)
        return self.fc(self.backend(sum(w * x for w, x in zip(weight, layers))))


def _read(path):
    if not path.exists():
        raise ModelMissing(f"缺少回放检测权重（{path}），请先从 Hugging Face 下载")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_encoder() -> nn.Module:
    """用 torchaudio 的 wav2vec2 装入 Hugging Face 版 XLS-R 300M 权重。"""
    from torchaudio.models import wav2vec2_model

    model = wav2vec2_model("layer_norm", CONV, True, 1024, 0.0, 128, 16, 24, 16, 0.0, 4096, 0.0, 0.0, True, 0.0, None)
    saved = {k.removeprefix("wav2vec2."): v for k, v in _read(ENCODER).items() if k.startswith("wav2vec2.")}
    saved.pop("masked_spec_embed")  # 只在预训练时用
    rename = lambda k: k if k.startswith("feature_ex") else "encoder." + k.replace("encoder.", "transformer.", 1)
    model.load_state_dict({rename(k): v for k, v in saved.items()})
    return model


class ReplayHead:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        saved = _read(HEAD)
        if saved["format"] != "vdd-head-v1" or saved["head"] != "layersum-aasist":
            raise ValueError(f"不认识这个回放检测头的格式（{HEAD}），请换回 vdd-head-v1 版本")
        self._live = saved["bonafide_index"]
        self._head = Head()
        self._head.load_state_dict(saved["state"])
        self._head.to(device).eval()
        self._encoder = load_encoder().to(device).eval()
        self._lock = threading.Lock()

    def risk(self, waves: list[np.ndarray]) -> np.ndarray:
        """每条语音一个回放风险，越高越像回放。输入为 16 kHz 单声道。"""
        scores = [np.empty(0, dtype=np.float32)]
        with self._lock, torch.inference_mode():
            for start in range(0, len(waves), BATCH):
                windows = np.stack([fixed_window(wave) for wave in waves[start : start + BATCH]])
                # 24 层都用原始输出，最后一层不再过 LayerNorm（与权重里的统计量对得上）
                layers, _ = self._encoder.extract_features(torch.from_numpy(windows).to(self.device))
                logits = self._head(layers).float().cpu().numpy()
                scores.append(logits[:, 1 - self._live] - logits[:, self._live])
        return np.concatenate(scores)
