"""声纹模型和防伪模型的封装。

声纹相似度：越高越像注册的人。
合成风险：越高越像合成的。回放风险：越高越像音箱放出来的。
风险不是概率，不同模型之间也不能直接比大小。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass

import numpy as np

from .config import MODELS, SAMPLE_RATE
from .models import DETECTION, missing

WINDOW = 64_600
LONGEST = 4 * SAMPLE_RATE  # 微调模型最多听 4 秒；不足 1 秒的循环补齐
# 自己微调的模型，见 training/。没有训练过就退回 Spectra-AASIST，这时没有回放检测
ROBUST = MODELS / "robust" / "robust.pt"
TRAINED = ROBUST.is_file()
REPLAY = "replay"
# 合成检测。排第一的用于判定，其余只作对照
ANTI_SPOOF = (("robust",) if TRAINED else ()) + ("spectra-aasist", "xlsr-sls", "aasist")
# 参与判定的风险，任意一项到了阈值就不放行
GATES = (ANTI_SPOOF[0], REPLAY) if TRAINED else (ANTI_SPOOF[0],)
NAMES = {"robust": "合成检测", REPLAY: "回放检测", "spectra-aasist": "Spectra-AASIST", "xlsr-sls": "XLSR-SLS",
         "aasist": "AASIST"}
RISK_RANGE = {"robust": (-10.0, 10.0), REPLAY: (-10.0, 10.0), "spectra-aasist": (-6.0, 6.0), "xlsr-sls": (0.0, 18.0),
              "aasist": (-8.0, 8.0)}  # 画图用的范围
PREEMPHASIS = {"spectra-aasist": 0.97}


class ModelMissing(RuntimeError):
    """权重不在本地。"""


def _require(model: str) -> None:
    lost = missing(tuple(item for item in DETECTION if item.model == model))
    if lost:
        raise ModelMissing(f"缺少 {model} 权重（{lost[0].local}），请运行 echo-alibi fetch")


def fixed_window(wave: np.ndarray) -> np.ndarray:
    """取前 64600 点；不够就循环重复。与三个模型的官方评测代码一致。"""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    return np.tile(wave, WINDOW // wave.size + 1)[:WINDOW]


def preemphasis(wave: np.ndarray, amount: float) -> np.ndarray:
    """抬高高频：每个点减去前一个点的若干倍。amount 为 0 时不变。"""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    return np.concatenate([wave[:1], wave[1:] - np.float32(amount) * wave[:-1]])


class AntiSpoof:
    def __init__(self, name: str) -> None:
        self.name = name
        self._session = None
        self._lock = threading.Lock()

    def _load(self):
        if self._session is None:
            _require(self.name)
            import torch  # noqa: F401  先加载 torch，onnxruntime 才能复用它带的 CUDA 库
            import onnxruntime as ort

            ort.set_default_logger_severity(3)
            path = next(item.path for item in DETECTION if item.model == self.name)
            wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            available = [name for name in wanted if name in ort.get_available_providers()]
            session = ort.InferenceSession(str(path), providers=available)
            noise = np.random.default_rng(0).normal(0, 0.05, (1, WINDOW)).astype(np.float32)
            session.run(None, {"wav": noise})  # 预热，避免首条耗时虚高
            self._session = session
        return self._session

    @property
    def device(self) -> str:
        return "GPU" if self._load().get_providers()[0].startswith("CUDA") else "CPU"

    def risk(self, wave: np.ndarray) -> float:
        window = fixed_window(preemphasis(wave, PREEMPHASIS.get(self.name, 0.0)))
        with self._lock:
            logits = self._load().run(None, {"wav": window[None]})[0]
        return float(-logits[0, 1])


class Robust:
    """自己微调的网络：一次推理同时给出合成和回放两种风险。"""

    def __init__(self) -> None:
        self._model, self._lock, self._last = None, threading.Lock(), None

    def batch(self, waves: np.ndarray) -> np.ndarray:
        """输入 (条数, 采样点)，返回 (条数, 2)：合成风险和回放风险。"""
        import torch

        if self._model is None:
            self._model = _load_robust()
        device = self._model.layer_weights.device
        with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            parts = self._model(torch.from_numpy(np.ascontiguousarray(waves, dtype=np.float32)).to(device))
        return torch.stack([part[:, 0] - part[:, 1] for part in parts], dim=1).float().cpu().numpy()

    def risks(self, wave: np.ndarray) -> np.ndarray:
        """同一条语音连着问两种风险时，只推理一次。"""
        with self._lock:
            if self._last is None or not np.array_equal(self._last[0], wave):
                size = max(SAMPLE_RATE, min(wave.size, LONGEST))
                self._last = wave.copy(), self.batch(np.resize(wave, size)[None])[0]
            return self._last[1]


@dataclass(frozen=True)
class RobustRisk:
    """取其中一种风险，用法和 AntiSpoof 一样。"""

    network: Robust
    index: int  # 0 合成，1 回放

    def risk(self, wave: np.ndarray) -> float:
        return float(self.network.risks(wave)[self.index])


def trained_limits(kind: str) -> dict[str, float]:
    """微调模型的阈值，和权重放在一起，由 training/calibrate.py 生成。"""
    path = ROBUST.with_name("limits.json")
    return json.loads(path.read_text(encoding="utf-8"))[kind] if path.is_file() else {}


def _load_robust():
    if not ROBUST.is_file():
        raise ModelMissing("缺少微调后的防伪模型，请运行 echo-alibi train")
    import torch

    from .training.network import load

    return load(ROBUST).to("cuda:0" if torch.cuda.is_available() else "cpu").eval()


def load_detectors() -> dict[str, AntiSpoof | RobustRisk]:
    """全部防伪检测器。合成和回放两种风险共用一次推理。"""
    detectors = {name: AntiSpoof(name) for name in ANTI_SPOOF if name != "robust"}
    network = Robust()
    return ({"robust": RobustRisk(network, 0), REPLAY: RobustRisk(network, 1)} if TRAINED else {}) | detectors


class SpeakerEncoder:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            _require("ecapa")
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            folder = str(MODELS / "ecapa")
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._model = EncoderClassifier.from_hparams(
                source=folder, savedir=folder, overrides={"pretrained_path": folder},
                run_opts={"device": device}, local_strategy=LocalStrategy.NO_LINK,
            )
            self._model.encode_batch(torch.randn(1, SAMPLE_RATE) * 0.05)  # 预热
        return self._model

    def embed(self, wave: np.ndarray) -> np.ndarray:
        """返回长度为 1 的声纹向量。"""
        import torch

        with self._lock, torch.inference_mode():
            vector = self._load().encode_batch(torch.from_numpy(np.ascontiguousarray(wave))[None])
        vector = vector.squeeze().float().cpu().numpy()
        return vector / np.linalg.norm(vector)


def voiceprint(vectors: list[np.ndarray]) -> np.ndarray:
    """多条注册语音取平均。"""
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean)
