"""读音频、检查质量、统一预处理。

所有组别走同一套处理：转 16 kHz 单声道、切掉首尾静音、统一响度。
已知 ASVspoof 类模型会把首尾静音长度当成线索，录音和合成文件的静音长度天然不同，
不切掉就会把“静音不一样”误当成“声音是合成的”。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

from .config import SAMPLE_RATE

TARGET_DBFS = -26.0
TRIM_MARGIN_S = 0.05
MIN_VOICED_S = 0.4
# 人声的响度有起伏，噪声没有。300 Hz 以上，CFAD 的语音及其 4 种模拟变体最小 12 dB，真实车内噪声最大 7 dB。
MIN_SWING_DB = 10.0
NO_SPEECH = "没有听到清楚的人声，可能是没说话，或者环境太吵"
_FRAME, _HOP = int(0.02 * SAMPLE_RATE), int(0.01 * SAMPLE_RATE)
# 行车噪声集中在低频，会盖过语音的响度起伏，所以找人声时只看 300 Hz 以上。送进模型的声音不受影响
_VOICE_BAND = butter(4, 300, btype="highpass", fs=SAMPLE_RATE, output="sos")


class BadAudio(ValueError):
    """音频不能用来打分，消息直接给用户看。"""


@dataclass(frozen=True)
class Clip:
    """预处理后的 16 kHz 单声道语音，以及处理前测得的质量指标。"""

    wave: np.ndarray
    voiced_s: float
    level_dbfs: float
    snr_db: float | None
    warnings: tuple[str, ...] = field(default=())


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return wave.mean(axis=1), rate
    except (sf.LibsndfileError, OSError):
        return _decode(path)  # Windows 录音机存的是 m4a，libsndfile 不支持


def _decode(path: str | Path) -> tuple[np.ndarray, int]:
    try:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            to_mono = av.AudioResampler(format="fltp", layout="mono", rate=stream.rate)
            blocks = [block.to_ndarray()[0] for frame in container.decode(stream) for block in to_mono.resample(frame)]
            blocks += [block.to_ndarray()[0] for block in to_mono.resample(None)]
            return np.concatenate(blocks).astype(np.float32), stream.rate
    except (av.FFmpegError, OSError, IndexError, ValueError) as exc:
        raise BadAudio(f"读不出这个音频文件：{exc}") from exc


def describe_import(path: str | Path) -> str:
    """导入来源说明。有损压缩会改掉高频细节，要留下记录。"""
    lossy = Path(path).suffix.lower() in {".m4a", ".mp3", ".aac", ".ogg", ".opus", ".wma", ".webm"}
    return f"导入={Path(path).name}" + ("（有损压缩）" if lossy else "")


def write_wav(path: Path, wave: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wave, -1.0, 1.0), rate, subtype="PCM_24")


def to_16k(wave: np.ndarray, rate: int) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        raise BadAudio("音频是空的")
    if not np.isfinite(wave).all():
        raise BadAudio("音频里有无效数值")
    return wave if rate == SAMPLE_RATE else soxr.resample(wave, rate, SAMPLE_RATE, quality="VHQ")


def _frame_db(wave: np.ndarray) -> np.ndarray:
    if wave.size < _FRAME:
        wave = np.pad(wave, (0, _FRAME - wave.size))
    frames = np.lib.stride_tricks.sliding_window_view(wave, _FRAME)[::_HOP]
    return 10 * np.log10(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)


def voiced_span(wave: np.ndarray) -> tuple[int, int]:
    """首个到末个有声段的采样范围。阈值随峰值和底噪自适应，忽略短于 60 ms 的突发声。"""
    level = _frame_db(sosfiltfilt(_VOICE_BAND, np.pad(wave, (0, max(0, _FRAME - wave.size)))))
    peak, floor = np.percentile(level, 95), np.percentile(level, 10)
    if peak < -60:
        raise BadAudio("几乎是静音，请检查麦克风是否静音、Windows 是否允许访问麦克风")
    if peak - floor < MIN_SWING_DB:
        raise BadAudio(NO_SPEECH)
    # 不低于底噪以上 5 dB，否则环境吵时首尾噪声切不掉
    threshold = max(min(max(peak - 35, floor + 8), peak - 15), floor + 5)
    active = np.concatenate([[False], level > threshold, [False]])
    edges = np.flatnonzero(active[1:] != active[:-1]).reshape(-1, 2)
    runs = edges[(edges[:, 1] - edges[:, 0]) >= 5]
    if runs.size == 0:
        raise BadAudio(NO_SPEECH)
    return int(runs[0, 0]) * _HOP, min(int(runs[-1, 1] - 1) * _HOP + _FRAME, wave.size)


def rms_dbfs(wave: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(wave, dtype=np.float64)) + 1e-12))


def set_level(wave: np.ndarray, target_dbfs: float, peak_limit: float = 0.99) -> np.ndarray:
    """调到目标响度；会削波时按峰值上限收小。"""
    gain = 10 ** ((target_dbfs - rms_dbfs(wave)) / 20)
    return (wave * min(gain, peak_limit / max(float(np.abs(wave).max()), 1e-9))).astype(np.float32)


def prepare(wave: np.ndarray, rate: int) -> Clip:
    raw_peak_ratio = float(np.mean(np.abs(np.asarray(wave)) >= 0.999)) if np.size(wave) else 0.0
    wave = to_16k(wave, rate)
    start, end = voiced_span(wave)
    voiced, outside = wave[start:end], np.concatenate([wave[:start], wave[end:]])
    voiced_s = voiced.size / SAMPLE_RATE
    if voiced_s < MIN_VOICED_S:
        raise BadAudio(f"有效语音只有 {voiced_s:.2f} 秒，至少需要 {MIN_VOICED_S} 秒")
    snr = rms_dbfs(voiced) - rms_dbfs(outside) if outside.size >= 0.2 * SAMPLE_RATE else None
    warnings = []
    if raw_peak_ratio > 0.001:
        warnings.append("有削波，请调低麦克风增益")
    if snr is not None and snr < 10:
        warnings.append("背景噪声偏大")
    margin = int(TRIM_MARGIN_S * SAMPLE_RATE)
    trimmed = wave[max(0, start - margin):min(wave.size, end + margin)]
    return Clip(set_level(trimmed, TARGET_DBFS), voiced_s, rms_dbfs(voiced), snr, tuple(warnings))
