"""声纹模型和防伪模型的封装。

声纹相似度：越高越像注册的人。
合成风险：官方“真人”得分取反，越高越可疑。它不是概率，不同模型之间也不能直接比大小。
"""

from __future__ import annotations

import threading

import numpy as np

from .config import MODELS, SAMPLE_RATE
from .models import DETECTION, missing

WINDOW = 64_600
# 排第一的用于判定，其余只作对照。想换判定模型，改这里的顺序即可
ANTI_SPOOF = ("spectra-aasist", "xlsr-sls", "aasist")
NAMES = {"spectra-aasist": "Spectra-AASIST", "xlsr-sls": "XLSR-SLS", "aasist": "AASIST"}
RISK_RANGE = {"spectra-aasist": (-6.0, 6.0), "xlsr-sls": (0.0, 18.0), "aasist": (-8.0, 8.0)}  # 画图用的范围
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
