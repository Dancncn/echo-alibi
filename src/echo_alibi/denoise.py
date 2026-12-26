"""训练和检验防伪模型用的几种降噪器，原理各不相同，统一成同一种调用方式。

车机真正用的降噪算法拿不到，所以用多种公开的降噪器代替。它们都只用 CPU，每次调用互不影响。
语音前面要留大约 0.5 秒纯噪声（cabin.Cabin 已经这样做）：wiener 靠这一段估计噪声，其他几种也要靠它适应环境。
"""

from __future__ import annotations

import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from filelock import FileLock

from .config import MODELS, SAMPLE_RATE
from .models import file_sha256

FOLDER = MODELS / "denoise"
_RAW = "https://raw.githubusercontent.com"
_GTCRN = f"{_RAW}/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/stream/onnx_models"
_DTLN = f"{_RAW}/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model"
_DPDF = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx"
WEIGHTS = {  # 本地文件名：固定版本的下载地址、SHA-256
    "gtcrn.onnx": (f"{_GTCRN}/gtcrn_simple.onnx", "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"),
    "dpdfnet.onnx": (f"{_DPDF}/baseline.onnx", "371d26182aff0e1e0d31354e24c81f79cd57458f5a7dd003fc10a7ebf64255e0"),
    "dtln_1.onnx": (f"{_DTLN}/model_1.onnx", "22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3"),
    "dtln_2.onnx": (f"{_DTLN}/model_2.onnx", "e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639"),
}
_LOCK, _LOADED = threading.RLock(), {}


@dataclass(frozen=True)
class Info:
    title: str
    principle: str
    source: str
    license: str
    build: Callable[[], Callable]


def weight(name: str) -> Path:
    """返回校验过的权重文件，没有就下载。多个进程同时要时只下载一次。"""
    (url, digest), path = WEIGHTS[name], FOLDER / name
    FOLDER.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path}.lock"):
        if not path.is_file():
            try:
                path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
            except OSError as exc:
                raise RuntimeError(f"降噪模型 {name} 下载失败，请检查网络或代理：{exc}") from exc
        if file_sha256(path) != digest:
            path.unlink()
            raise RuntimeError(f"降噪模型 {name} 不完整，已删除，请重试")
    return path


def _session(name: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(weight(name)), options, providers=["CPUExecutionProvider"])


def _stream(wave: np.ndarray, size: int, hop: int, step: Callable, states: list, delay: int = 0) -> np.ndarray:
    """逐帧处理再叠加还原。每条语音用自己的一份 states；delay 是模型自带的延迟，在这里去掉。"""
    padded, states = np.pad(wave, (size - hop, delay + size)), list(states)
    output = np.zeros(padded.size)
    for start in range(0, padded.size - size + 1, hop):
        output[start: start + size] += step(padded[start: start + size], states)
    return output[size - hop + delay:][: wave.size]


def _masking(session, window: np.ndarray, shape: tuple) -> Callable:
    """GTCRN 和 DPDFNet 的输入输出都是复数频谱，只是形状不同。返回处理一帧的函数。"""
    names = [item.name for item in session.get_inputs()]

    def step(frame: np.ndarray, states: list) -> np.ndarray:
        spectrum = np.fft.rfft(frame * window)
        parts = np.stack([spectrum.real, spectrum.imag], axis=-1).astype(np.float32).reshape(shape)
        result, *states[:] = session.run(None, dict(zip(names, [parts, *states])))
        return np.fft.irfft(result.reshape(-1, 2) @ (1, 1j)) * window

    return step


def _gtcrn() -> Callable:
    session = _session("gtcrn.onnx")
    step = _masking(session, np.sqrt(np.hanning(513)[:-1]), (1, 257, 1, 2))
    states = [np.zeros(item.shape, np.float32) for item in session.get_inputs()[1:]]
    return lambda wave: _stream(wave, 512, 256, step, states)


def _dpdfnet() -> Callable:
    session = _session("dpdfnet.onnx")
    step = _masking(session, np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(320) + 0.5) / 320) ** 2), (1, 1, 161, 2))
    meta = session.get_modelmeta().custom_metadata_map
    start = [float(value) for key in ("erb_norm_init", "spec_norm_init") for value in meta[key].split(",")]
    state = np.pad(np.array(start, np.float32), (0, int(meta["state_size"]) - len(start)))
    return lambda wave: _stream(wave, 320, 160, step, [state], delay=640)


def _dtln() -> Callable:
    first, second = _session("dtln_1.onnx"), _session("dtln_2.onnx")

    def step(frame: np.ndarray, states: list) -> np.ndarray:
        spectrum = np.fft.rfft(frame)
        size = np.abs(spectrum)[None, None].astype(np.float32)
        mask, states[0] = first.run(None, {"input_2": size, "input_3": states[0]})
        rough = np.fft.irfft(spectrum * mask[0, 0])[None, None].astype(np.float32)
        block, states[1] = second.run(None, {"input_4": rough, "input_5": states[1]})
        return block[0, 0]

    return lambda wave: _stream(wave, 512, 128, step, [np.zeros((1, 2, 128, 2), np.float32)] * 2)


def _webrtc() -> Callable:
    try:
        from pywebrtc_audio import NoiseSuppressor
    except ImportError as exc:
        raise RuntimeError("缺少 WebRTC 降噪组件，请运行 pip install --no-deps pywebrtc-audio==0.2.0") from exc
    # 级别 2 最多压低 18 dB。它会跟踪噪声，所以每条语音用一个新的；算法自带 96 个采样的延迟
    return lambda wave: NoiseSuppressor(SAMPLE_RATE, 1, 2).process(np.pad(wave, (0, 96)))[96:]


def _metricgan() -> Callable:
    from .audio import TARGET_DBFS, rms_dbfs, set_level
    from .cabin import NeuralDenoiser
    # NeuralDenoiser 看到显卡就会用。训练的每个子进程都占一份显存会挤掉训练本身，所以加载时让它以为没有显卡
    with patch("torch.cuda.is_available", return_value=False):
        model = NeuralDenoiser()
    parts = model._model.hparams
    parts.resynth = partial(parts.resynth, normalize_wavs=False)  # 否则每句的峰值都会被拉到 1
    # 它会先调响度，这里还原
    return lambda wave: model(wave) * 10 ** ((rms_dbfs(wave) - rms_dbfs(set_level(wave, TARGET_DBFS))) / 20)


DENOISERS = {
    "wiener": Info("维纳滤波", "传统信号处理：用开口前的噪声估计每个频率该压低多少", "本项目 cabin.wiener", "MIT",
                   lambda: import_module(".cabin", __package__).wiener),
    "metricgan": Info("MetricGAN+", "双向 LSTM 估计幅度掩蔽，以听感评分为训练目标，要听完整句才能处理",
                      "huggingface.co/speechbrain/metricgan-plus-voicebank", "Apache-2.0", _metricgan),
    "gtcrn": Info("GTCRN", "超轻量卷积循环网络，估计复数掩蔽，同时修正幅度和相位", "github.com/Xiaobin-Rong/gtcrn", "MIT", _gtcrn),
    "dpdfnet": Info("DPDFNet（baseline 版）", "先按听觉频带调增益，再对低频用相邻几帧做深度滤波，和 DeepFilterNet2 同类",
                    "huggingface.co/Ceva-IP/DPDFNet", "Apache-2.0", _dpdfnet),
    "dtln": Info("DTLN", "两级 LSTM：先做幅度掩蔽，再在学出来的时域特征上重建波形", "github.com/breizhn/DTLN", "MIT", _dtln),
    "webrtc": Info("WebRTC 降噪", "传统统计方法：边听边跟踪噪声，按语音出现的概率压低，浏览器通话在用",
                   "pypi.org/project/pywebrtc-audio 0.2.0", "封装 Apache-2.0，WebRTC 本身 BSD-3-Clause", _webrtc),
}


class Denoiser:
    """16 kHz 单声道进，同样长度、时间对齐的 float32 出。传给子进程时只传名字，由子进程自己加载。"""

    def __init__(self, name: str) -> None:
        self.name, self._run = name, DENOISERS[name].build()

    def __reduce__(self):
        return load, (self.name,)

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1 or wave.size == 0 or not np.isfinite(wave).all():
            raise ValueError("降噪只接受 16 kHz 单声道语音，不能是空的，也不能有无效数值")
        padded = np.pad(wave, (0, max(0, SAMPLE_RATE // 10 - wave.size)))  # 太短时 wiener 算不了
        return np.ascontiguousarray(self._run(padded)[: wave.size], dtype=np.float32)


def load(name: str) -> Denoiser:
    """按名字取降噪器，同一个进程里只加载一次。第一次使用时下载权重，之后可以离线。"""
    if name not in DENOISERS:
        raise ValueError(f"没有名为“{name}”的降噪器，可选：{'、'.join(DENOISERS)}")
    with _LOCK:
        return _LOADED.get(name) or _LOADED.setdefault(name, Denoiser(name))
