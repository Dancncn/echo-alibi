"""把干净语音变成真实采集条件下的录音，训练时随机组合。

真人开口：  人声 → 车内反射 → 麦克风
便携音箱：  语音 → 音箱失真和频响 → 车内反射 → 麦克风
车载音响：  语音 → 失真 → 车载音响到麦克风的实测响应
音箱频响和车内反射各有一部分用实测响应，其余随机生成。
之后两边走同样的处理：车内噪声 → 高通 → 降噪 → 自动增益 → 压缩编码。
两边只差“有没有经过音箱”，模型才学不到别的捷径。
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import av
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, sosfilt

from ..audio import TARGET_DBFS, set_level
from ..cabin import _HIGHPASS, band_level
from ..config import SAMPLE_RATE

LEAD = SAMPLE_RATE // 2  # 语音前后各留半秒环境声：降噪器要靠它估计噪声
_TAPS = 512
_HZ = np.fft.rfftfreq(2 * _TAPS, 1 / SAMPLE_RATE)
CODECS = {"aac": ("adts", 24_000, 96_000), "libmp3lame": ("mp3", 24_000, 96_000), "libopus": ("ogg", 12_000, 48_000)}


def between(rng: np.random.Generator, low: float, high: float) -> float:
    """按倍数均匀取值，适合频率。"""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _response(level_db: np.ndarray) -> np.ndarray:
    """由频响曲线得到最小相位的冲激响应，不会产生提前的回声。"""
    cepstrum = np.fft.irfft(level_db * (np.log(10) / 20))
    cepstrum[1:_TAPS] *= 2
    cepstrum[_TAPS + 1:] = 0
    return np.fft.irfft(np.exp(np.fft.rfft(cepstrum)))[:_TAPS]


def _curve(rng: np.random.Generator, cut: tuple[float, float], order: int, bumps: int, height: float) -> np.ndarray:
    """随机频响：低频滚降，加上若干个起伏。"""
    level = -10 * order * np.log10(1 + (between(rng, *cut) / np.maximum(_HZ, 20.0)) ** 2)
    for _ in range(bumps):
        centre, width = between(rng, 150, 7500), rng.uniform(0.15, 1.0)
        level += rng.normal(0, height) * np.exp(-0.5 * (np.log2(np.maximum(_HZ, 20.0) / centre) / width) ** 2)
    return level


def distort(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """音箱的失真：音量越大越明显。"""
    drive = wave / (np.abs(wave).max() + 1e-9)
    drive = drive + rng.normal(0, 0.05) * drive**2 + rng.normal(0, 0.08) * drive**3
    return np.tanh(drive * rng.uniform(1, 3)) if rng.random() < 0.3 else drive


def loudspeaker(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """随机的小音箱：低频放不出来，频响有起伏。"""
    level = _curve(rng, (90, 500), int(rng.integers(1, 4)), int(rng.integers(3, 8)), 5.0)
    if rng.random() < 0.5:
        level -= 10 * int(rng.integers(1, 4)) * np.log10(1 + (_HZ / between(rng, 3500, 8000)) ** 4)
    return fftconvolve(wave, _response(level))


def microphone(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """麦克风的频响，比音箱平坦。有些手机会压低高频。"""
    level = _curve(rng, (40, 150), 1, int(rng.integers(1, 5)), 2.0)
    if rng.random() < 0.3:
        level -= 10 * np.log10(1 + (_HZ / between(rng, 3000, 8000)) ** 4)
    return fftconvolve(wave, _response(level))


def auto_gain(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """手机常见的自动增益：小声抬高，停顿处的底噪也跟着变大。真人和回放都会遇到，不能让模型把它当成音箱的特征。"""
    level = 10 * np.log10(uniform_filter1d(np.square(wave), SAMPLE_RATE // 20) + 1e-10)
    lift = np.clip((np.percentile(level, 90) - level) * rng.uniform(0.2, 0.7), 0, rng.uniform(6, 18))
    return wave * 10 ** (uniform_filter1d(lift, int(rng.uniform(0.05, 0.4) * SAMPLE_RATE)) / 20)


def room(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """车内或小房间的反射：几个早期反射加一段衰减。"""
    decay, size = between(rng, 0.05, 0.4), int(0.3 * SAMPLE_RATE)
    seconds = np.arange(size) / SAMPLE_RATE
    response = rng.normal(size=size) * np.exp(-6.908 * seconds / decay)
    response[: int(0.0015 * SAMPLE_RATE)] = 0
    for delay in rng.uniform(0.0008, 0.012, int(rng.integers(2, 7))):
        response[int(delay * SAMPLE_RATE)] += rng.normal(0, 3.0)
    response *= np.sqrt(10 ** (-rng.uniform(0, 18) / 10) / np.sum(response**2))
    response[0] = 1.0
    return fftconvolve(wave, response)


def _through(wave: np.ndarray, responses: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return fftconvolve(wave, responses[rng.integers(len(responses))])


def codec(wave: np.ndarray, name: str, bit_rate: int) -> np.ndarray:
    """压缩再解压。长度和输入一致。"""
    container, buffer = CODECS[name][0], io.BytesIO()
    samples = (np.clip(wave, -1, 1) * 32767).astype(np.int16)
    rate = 48_000 if name == "libopus" else SAMPLE_RATE
    with av.open(buffer, "w", format=container) as out:
        stream = out.add_stream(name, rate=rate, layout="mono")
        stream.bit_rate = bit_rate
        frame = av.AudioFrame.from_ndarray(samples[None], format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        convert = av.AudioResampler(stream.format, "mono", rate, frame_size=stream.frame_size or None)
        for piece in [*convert.resample(frame), *convert.resample(None)]:
            out.mux(stream.encode(piece))
        out.mux(stream.encode(None))
    buffer.seek(0)
    with av.open(buffer) as source:
        convert = av.AudioResampler("flt", "mono", SAMPLE_RATE)
        pieces = [piece.to_ndarray()[0] for frame in source.decode(audio=0) for piece in convert.resample(frame)]
        pieces += [piece.to_ndarray()[0] for piece in convert.resample(None)]
    decoded = np.concatenate(pieces)
    lag = _delay(wave, decoded)
    return np.pad(decoded[lag:], (0, max(0, wave.size - decoded.size + lag)))[: wave.size]


def _delay(wave: np.ndarray, decoded: np.ndarray, limit: int = 3200) -> int:
    """编码器会在开头补一小段，找出来切掉。"""
    size = min(wave.size, decoded.size, 2 * SAMPLE_RATE)
    match = fftconvolve(decoded[: size + limit], wave[:size][::-1])[size - 1: size - 1 + limit]
    return int(np.argmax(match)) if match.size else 0


@dataclass(frozen=True)
class Scene:
    """一次随机的采集。各项都是实测数据；没有实测的部分随机生成。"""

    chains: Sequence[np.ndarray]  # 便携音箱到麦克风
    mouths: Sequence[np.ndarray]  # 车内人嘴位置到麦克风
    stereos: Sequence[np.ndarray]  # 车载音响到麦克风
    noise: Sequence[np.ndarray]
    denoisers: Sequence[Callable[[np.ndarray], np.ndarray]]

    def __call__(self, wave: np.ndarray, rng: np.random.Generator, play: bool, far: bool = False,
                 mode: str = "random") -> np.ndarray:
        """play 表示让语音先经过音箱。far 表示原件本身就是远场录音，不再叠加车内反射。"""
        size = wave.size
        if play:
            wave = distort(wave, rng)
            if len(self.stereos) and rng.random() < 0.35:
                wave = _through(wave, self.stereos, rng)
            else:
                wave = _through(wave, self.chains, rng) if len(self.chains) and rng.random() < 0.5 else loudspeaker(wave, rng)
                wave = self._cabin(wave, rng)
        elif not far:
            wave = self._cabin(wave, rng)
        if rng.random() < 0.5:
            wave = microphone(wave, rng)
        return self.pick_up(wave[:size], rng, mode)

    def _cabin(self, wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        kind = rng.random()
        if len(self.mouths) and kind < 0.45:
            return _through(wave, self.mouths, rng)
        return room(wave, rng) if kind < 0.75 else wave
    def pick_up(self, wave: np.ndarray, rng: np.random.Generator, mode: str = "random") -> np.ndarray:
        """叠加环境声，再走车机的前端处理。"""
        size, wave = wave.size, np.pad(set_level(wave, TARGET_DBFS), LEAD).astype(np.float64)
        if mode == "noisy":
            in_car = len(self.noise) > 0
        elif mode == "clean":
            in_car = False
        else:
            in_car = len(self.noise) > 0 and rng.random() < 0.65
        if in_car:
            wave += self._noise(wave, size, rng, rng.uniform(0, 30))
        elif rng.random() < 0.7:
            wave += _hiss(wave, size, rng, rng.uniform(15, 50))
        if rng.random() < (0.8 if in_car else 0.2):
            wave = sosfilt(_HIGHPASS, wave)
        if len(self.denoisers) and (mode == "noisy" or rng.random() < (0.65 if in_car else 0.25)):
            cleaned = self.denoisers[rng.integers(len(self.denoisers))](set_level(wave, TARGET_DBFS))
            keep = rng.uniform(0, 0.3) if rng.random() < 0.4 else 0.0  # 有些前端会保留一点原声
            wave = (1 - keep) * cleaned + keep * set_level(wave, TARGET_DBFS)
        wave = wave[LEAD: LEAD + size]
        if rng.random() < 0.3:
            wave = auto_gain(wave, rng)
        if rng.random() < 0.2:
            name = list(CODECS)[rng.integers(len(CODECS))]
            wave = codec(set_level(wave, TARGET_DBFS), name, int(between(rng, *CODECS[name][1:])))
        return set_level(np.asarray(wave, dtype=np.float32), TARGET_DBFS)

    def _noise(self, wave: np.ndarray, size: int, rng: np.random.Generator, snr_db: float) -> np.ndarray:
        block = self.noise[rng.integers(len(self.noise))]
        start = int(rng.integers(max(1, block.size - wave.size)))
        block = np.resize(block[start:], wave.size).astype(np.float64)
        return block * 10 ** ((band_level(wave[LEAD: LEAD + size]) - snr_db - band_level(block)) / 20)


def _hiss(wave: np.ndarray, size: int, rng: np.random.Generator, snr_db: float) -> np.ndarray:
    """设备底噪：从白噪声到低频更重的噪声。"""
    spectrum = np.fft.rfft(rng.normal(size=wave.size))
    spectrum /= np.maximum(np.fft.rfftfreq(wave.size, 1 / SAMPLE_RATE), 50.0) ** rng.uniform(0, 1)
    noise = np.fft.irfft(spectrum, wave.size)
    return noise * 10 ** ((band_level(wave[LEAD: LEAD + size]) - snr_db - band_level(noise)) / 20)
