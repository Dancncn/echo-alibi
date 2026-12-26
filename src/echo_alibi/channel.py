"""用软件单独模拟播放链路的每一种变化，定位模型从哪一步开始失效。

这不是某一台音箱的仿真。真实重录（C、D）才是主结果，这里只用来拆原因。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .audio import rms_dbfs, voiced_span
from .config import SAMPLE_RATE

STAGES = {
    "raw": "原始文件",
    "band": "只限频带",
    "reverb": "只加混响",
    "noise": "只加噪声",
    "all": "三种叠加",
}
BAND_HZ = (200.0, 7000.0)
RT60_S = 0.3
DIRECT_TO_REVERB_DB = 5.0
SNR_DB = 20.0


def simulate(stage: str, wave: np.ndarray, seed: int) -> np.ndarray:
    """输入输出都是 16 kHz 单声道。同一个 seed 结果固定。"""
    if stage not in STAGES:
        raise ValueError(f"未知的模拟步骤：{stage}")
    rng = np.random.default_rng(seed)
    if stage in ("band", "all"):
        wave = _band(wave)
    if stage in ("reverb", "all"):
        wave = _reverb(wave, rng)
    if stage in ("noise", "all"):
        wave = _noise(wave, rng)
    return np.asarray(wave, dtype=np.float32)


def _band(wave: np.ndarray) -> np.ndarray:
    return sosfilt(butter(4, BAND_HZ, btype="bandpass", fs=SAMPLE_RATE, output="sos"), wave)


def _reverb(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = int(RT60_S * SAMPLE_RATE)
    seconds = np.arange(size) / SAMPLE_RATE
    response = rng.normal(size=size) * np.exp(-6.908 * seconds / RT60_S)
    response[: int(0.002 * SAMPLE_RATE)] = 0
    response *= np.sqrt(10 ** (-DIRECT_TO_REVERB_DB / 10) / np.sum(response**2))
    response[0] = 1.0
    return fftconvolve(wave, response)


def _noise(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.normal(size=wave.size))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(wave.size, 1 / SAMPLE_RATE), 50.0))
    noise = np.fft.irfft(spectrum, wave.size)
    start, end = voiced_span(wave)
    gain = 10 ** ((rms_dbfs(wave[start:end]) - SNR_DB - rms_dbfs(noise)) / 20)
    return wave + noise * gain
