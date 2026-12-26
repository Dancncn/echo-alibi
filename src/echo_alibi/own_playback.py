"""检查一句口令是不是车机自己的音响放出来的。

车机知道自己正在播放什么。把播放信号（参考）经过一条线性声学路径去拟合麦克风信号，拟合得上的
部分来自音响，拟合不上又比底噪响的部分来自别处。思路和回声消除相同，不需要训练模型。
只管车载音响这一种攻击。要用降噪之前的麦克风信号：降噪的增益随时间变，会破坏线性关系。
两个已知漏洞：播放声比人声响 5 dB 以上时会误判真人，听口令前要先压低音量；播放口令时车里另有人
大声说话，会漏判。
"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import uniform_filter
from scipy.signal import butter, sosfiltfilt, stft

from .config import SAMPLE_RATE

THRESHOLD = 0.5  # 用一半说话人的仿真定的：漏判和误判之和在 0.46–0.56 之间最小
MIN_S = 0.5
MAX_DELAY_S = 0.55  # 要求 0.5 秒，另加声音从音响传到麦克风的时间
_RATE = SAMPLE_RATE // 2  # 只看 3400 Hz 以下，降到 8 kHz 计算
_BAND = butter(4, (300, 3400), btype="bandpass", fs=SAMPLE_RATE, output="sos")
_DRIFTS = (0.0, -67e-6, 67e-6)  # 采样时钟偏差的候选值，±100 ppm 内最多差 33 ppm
_TAPS, _LEAD = int(0.048 * _RATE), int(0.008 * _RATE)  # 滤波器共 48 毫秒，从对齐点之前 8 毫秒开始
_FOLDS, _BLOCK = 4, int(0.1 * _RATE)
_NOISE_MARGIN = 3.0
_KNOWN_WEIGHT = 0.1


def explained(mic: np.ndarray, reference: np.ndarray) -> float:
    """口令的能量有多大比例能由正在播放的内容解释，0 到 1。只看 300–3400 Hz。

    两个输入都是 16 kHz 单声道，从同一时刻开始，时间差不超过 0.5 秒。没有播放时参考可以全是 0。
    背景音乐总能被解释，所以不能看整段能量：先扣掉底噪，再把权重放在没被解释的声音最响的时频格上。
    真人开口时，这些格子就是他的口令，解释不了；口令来自音响时，剩下的只有零头，比例接近 1。
    """
    heard, reference = _band(mic, "麦克风"), _band(reference, "参考")
    heard = heard[::2]
    lag = _delay(heard, reference[::2])
    guess = min((_predict(heard, _shift(reference, heard.size, lag, drift)) for drift in _DRIFTS),
                key=lambda wave: np.sum((heard - wave) ** 2))
    # 32 毫秒一帧，在 250 Hz × 48 毫秒的格子里取平均，减少底噪的随机起伏
    known, rest = (uniform_filter(np.abs(stft(wave, _RATE, nperseg=256)[2]) ** 2, (8, 3))
                   for wave in (guess, heard - guess))
    live = (known + rest).sum(axis=0)
    live = live > 1e-6 * live.max()  # 补零的空白帧不能拿来估计底噪
    if not live.any():
        return 0.0
    known, rest = known[:, live], rest[:, live]
    rest = np.maximum(rest - _NOISE_MARGIN * np.quantile(rest, 0.2, axis=1, keepdims=True), 0)
    weight = rest + _KNOWN_WEIGHT * known
    return float(np.sum(weight * known / (known + rest + 1e-20)) / (weight.sum() + 1e-20))


def is_own_playback(mic: np.ndarray, reference: np.ndarray) -> bool:
    return explained(mic, reference) >= THRESHOLD


def _band(wave: np.ndarray, name: str) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 1:
        raise ValueError(f"{name}信号必须是单声道")
    if wave.size < MIN_S * SAMPLE_RATE:
        raise ValueError(f"{name}信号只有 {wave.size / SAMPLE_RATE:.2f} 秒，至少需要 {MIN_S} 秒")
    if not np.isfinite(wave).all():
        raise ValueError(f"{name}信号里有无效数值")
    # 首尾补的零不参与滤波：车内低频噪声很强，从零突然开始会变成一声宽带的“咔嗒”
    sound, result = np.flatnonzero(wave), np.zeros(wave.size)
    if sound.size and np.ptp(sound) >= 0.1 * SAMPLE_RATE:
        inside = slice(sound[0], sound[-1] + 1)
        result[inside] = sosfiltfilt(_BAND, wave[inside])
    return result


def _delay(heard: np.ndarray, played: np.ndarray) -> int:
    """麦克风比参考晚多少个采样（8 kHz）。用白化互相关，取 5 毫秒内能量最大的位置。"""
    reach = int(MAX_DELAY_S * _RATE)
    size = next_fast_len(heard.size + played.size + 2 * reach, real=True)
    cross = rfft(heard, size) * rfft(played, size).conj()
    strength = np.abs(cross)
    lags = np.arange(-reach, reach + 1)
    peak = irfft(cross / (strength + 1e-3 * strength.max() + 1e-20), size)[lags]
    return int(lags[np.convolve(peak**2, np.ones(int(0.005 * _RATE)), "same").argmax()])


def _shift(reference: np.ndarray, size: int, lag: int, drift: float) -> np.ndarray:
    """按时间差和时钟偏差取出参考信号，降到 8 kHz，前面多留一段给滤波器。"""
    at = 2 * (1 + drift) * (np.arange(1 - _TAPS, size) - lag + _LEAD)
    inside = (at >= 0) & (at <= reference.size - 1)
    played = np.zeros(at.size, dtype=np.float32)
    played[inside] = CubicSpline(np.arange(reference.size), reference)(at[inside])
    return played


def _predict(heard: np.ndarray, played: np.ndarray) -> np.ndarray:
    """最小二乘估计声学路径，返回参考信号在麦克风处的样子。

    交叉验证：每 0.1 秒一块，轮流用四分之三的块估计、预测剩下的四分之一，短口令也不会虚高。
    """
    rows = np.lib.stride_tricks.sliding_window_view(played, _TAPS)
    fold = np.arange(heard.size) // _BLOCK % _FOLDS
    parts = [rows[fold == k] for k in range(_FOLDS)]
    grams = np.stack([part.T @ part for part in parts]).astype(np.float64)
    sides = np.stack([part.T @ heard[fold == k].astype(np.float32) for k, part in enumerate(parts)]).astype(np.float64)
    guess = np.zeros(heard.size)
    for k, part in enumerate(parts):
        gram = grams.sum(axis=0) - grams[k]
        gram[np.diag_indices(_TAPS)] += 1e-3 * np.trace(gram) / _TAPS + 1e-12
        guess[fold == k] = part @ cho_solve(cho_factor(gram), sides.sum(axis=0) - sides[k]).astype(np.float32)
    return guess
