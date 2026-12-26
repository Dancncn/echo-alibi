import numpy as np
import pytest

from conftest import RATE, make_speech
from echo_alibi.audio import (MIN_VOICED_S, TARGET_DBFS, BadAudio, describe_import, prepare, read_audio, rms_dbfs,
                              write_wav)


def rumble(size: int) -> np.ndarray:
    """像行车噪声一样集中在低频的轰鸣。"""
    wave = np.cumsum(np.random.default_rng(0).normal(0, 1, size))
    return (0.4 * (wave - wave.mean()) / np.abs(wave).max()).astype(np.float32)


def test_silence_length_does_not_change_model_input():
    speech = make_speech(silence=0.0)
    short = np.concatenate([np.zeros(RATE // 5, np.float32), speech, np.zeros(RATE // 5, np.float32)])
    long = np.concatenate([np.zeros(2 * RATE, np.float32), speech, np.zeros(RATE, np.float32)])
    a, b = prepare(short, RATE).wave, prepare(long, RATE).wave
    assert abs(a.size - b.size) <= RATE * 0.02


def test_loudness_is_equalised():
    for level in (0.01, 0.2):
        assert rms_dbfs(prepare(make_speech(level=level), RATE).wave) == pytest.approx(TARGET_DBFS, abs=0.1)


def test_other_sample_rates_and_stereo_are_accepted(tmp_path):
    import soxr

    wave = soxr.resample(make_speech(), RATE, 48_000)
    write_wav(tmp_path / "x.wav", np.stack([wave, wave], axis=1), 48_000)
    loaded, rate = read_audio(tmp_path / "x.wav")
    assert loaded.ndim == 1 and rate == 48_000
    assert prepare(loaded, rate).voiced_s == pytest.approx(1.2, abs=0.1)


@pytest.mark.parametrize("wave, message", [
    (np.zeros(0, np.float32), "空"),
    (np.zeros(RATE * 2, np.float32), "静音"),
    (np.full(RATE, np.nan, np.float32), "无效"),
    (make_speech(seconds=MIN_VOICED_S / 2), "有效语音只有"),
])
def test_unusable_audio_is_rejected_with_a_reason(wave, message):
    with pytest.raises(BadAudio, match=message):
        prepare(wave, RATE)


def test_windows_recorder_m4a_is_decoded(tmp_path):
    import av

    path = tmp_path / "录音.m4a"
    wave = make_speech(level=0.2)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=RATE, layout="mono")
        frame = av.AudioFrame.from_ndarray(wave[None], format="fltp", layout="mono")
        frame.sample_rate = RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    loaded, rate = read_audio(path)
    assert rate == RATE and prepare(loaded, rate).voiced_s == pytest.approx(1.2, abs=0.15)
    assert "有损" in describe_import(path) and "有损" not in describe_import("x.wav")


def test_speech_is_found_under_road_rumble():
    """回归：行驶时的低频轰鸣比人声响得多，曾导致人声被拒收，或把轰鸣当成人声。"""
    speech = make_speech()
    assert prepare(speech + rumble(speech.size), RATE).voiced_s == pytest.approx(1.2, abs=0.15)
    with pytest.raises(BadAudio):
        prepare(rumble(speech.size), RATE)


def test_not_an_audio_file(tmp_path):
    (tmp_path / "x.wav").write_text("hello")
    with pytest.raises(BadAudio, match="读不出"):
        read_audio(tmp_path / "x.wav")


def test_clipping_and_noise_are_flagged():
    clipped = np.clip(make_speech(level=2.0), -1, 1)
    assert any("削波" in text for text in prepare(clipped, RATE).warnings)
    assert any("噪声" in text for text in prepare(make_speech() + rumble(make_speech().size), RATE).warnings)


@pytest.mark.parametrize("speech", [0.0, 1.0])
def test_room_noise_is_never_accepted_as_speech(speech):
    """回归：没人说话时，底噪曾被当成 3 秒有效语音存进样本。"""
    noise = np.random.default_rng(0).normal(0, 0.06, make_speech().size).astype(np.float32)
    with pytest.raises(BadAudio, match="人声"):
        prepare(make_speech() * speech + noise, RATE)
