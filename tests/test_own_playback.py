import numpy as np
import pytest
from scipy.signal import fftconvolve

from conftest import RATE, make_speech
from echo_alibi.own_playback import THRESHOLD, explained, is_own_playback

SIZE = int(2.6 * RATE)


def command(seed: int = 0) -> np.ndarray:
    """1.2 秒口令，前面 0.5 秒、后面 0.9 秒空白。"""
    wave = make_speech(silence=0.0, seed=seed).astype(np.float64)
    return np.pad(wave, (RATE // 2, SIZE - RATE // 2 - wave.size))


def music(seed: int = 0) -> np.ndarray:
    """每 0.25 秒换一次和弦，加鼓点。"""
    rng, t = np.random.default_rng(seed), np.arange(SIZE) / RATE
    beat = (t // 0.25).astype(int)
    notes = 220 * 2 ** (rng.integers(0, 24, (beat.max() + 1, 3)) / 12)
    chords = sum(np.sin(2 * np.pi * notes[beat, voice] * k * t) / k for voice in range(3) for k in range(1, 6))
    return 0.03 * (chords + 3 * rng.normal(size=SIZE) * np.exp(-(t % 0.25) / 0.02))


def through_car(wave: np.ndarray, seed: int, delay_s: float = 0.0, ppm: float = 0.0) -> np.ndarray:
    """一条随机的车内声学路径：直达声加 40 毫秒左右的衰减反射，再加时间差和时钟偏差。"""
    rng, t = np.random.default_rng(seed), np.arange(int(0.05 * RATE)) / RATE
    path = 0.3 * rng.normal(size=t.size) * np.exp(-t / 0.008)
    path[20] += 1.0
    at = np.arange(wave.size) * (1 + ppm * 1e-6) - delay_s * RATE
    return np.interp(at, np.arange(wave.size), fftconvolve(wave, path)[: wave.size], left=0)


def noise(level: float = 0.005) -> np.ndarray:
    return np.random.default_rng(99).normal(0, level, SIZE)


@pytest.mark.parametrize("delay_s, ppm", [(0.0, 0), (0.2, 100), (0.5, -100)])
def test_command_from_the_car_speakers_is_caught_at_any_delay(delay_s, ppm):
    mic = through_car(command(), 1, delay_s, ppm) + noise()
    assert explained(mic, command()) > 0.8
    assert is_own_playback(mic, command())


def test_command_mixed_with_music_is_still_caught():
    played = command() + music()
    assert is_own_playback(through_car(played, 1, 0.1) + noise(), played)


def test_nothing_playing_gives_almost_zero():
    mic = through_car(command(), 2) + noise()
    assert explained(mic, np.zeros(SIZE)) == 0
    assert explained(mic, music()) < 0.2  # 有播放信号，但车里听不到
    assert explained(np.zeros(SIZE), command()) == 0


@pytest.mark.parametrize("playing", [music(), command(seed=5)], ids=["music", "radio speech"])
def test_person_speaking_over_playback_is_not_blamed(playing):
    voice, background = through_car(command(), 2), through_car(playing, 1, 0.1)
    background *= np.sqrt(np.mean(voice**2) / np.mean(background**2))
    mic = voice + background + noise()
    assert explained(mic, playing) < THRESHOLD
    assert not is_own_playback(mic, playing)
    assert explained(background + noise(), playing) > 0.8  # 同样的背景，没人说话时能解释


def test_zero_padding_does_not_hide_the_playback():
    mic = through_car(command(), 1, 0.1) + noise(0.03)
    mic[: int(0.55 * RATE)] = mic[int(1.85 * RATE):] = 0
    assert explained(mic, command()) > 0.8


def test_volume_does_not_matter():
    mic = through_car(command(), 1, 0.1) + noise()
    assert explained(0.01 * mic, 5 * command()) == pytest.approx(explained(mic, command()), abs=0.01)


@pytest.mark.parametrize("bad, message", [
    (np.zeros(0), "至少需要"), (np.zeros(RATE // 10), "至少需要"),
    (np.zeros((RATE, 2)), "单声道"), (np.full(RATE, np.nan), "无效数值")])
def test_unusable_input_is_explained(bad, message):
    with pytest.raises(ValueError, match="麦克风.*" + message):
        explained(bad, command())
    with pytest.raises(ValueError, match="参考.*" + message):
        explained(command(), bad)
