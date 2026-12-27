import io

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import RATE, FakeDetector, FakeEncoder, make_speech
from echo_alibi import cabin
from echo_alibi.cabin import STAGES, Cabin, band_level, beamform, wiener
from echo_alibi.judge import Judge
from echo_alibi.scorers import ANTI_SPOOF


@pytest.fixture(scope="module")
def noise():
    """四个麦克风的噪声：一个方向性噪声源依次晚到，再加各自独立的底噪。"""
    rng = np.random.default_rng(0)
    source = rng.normal(0, 0.05, 6 * RATE + 40)
    return np.stack([source[40 - 3 * mic: 40 - 3 * mic + 6 * RATE] + rng.normal(0, 0.005, 6 * RATE)
                     for mic in range(cabin.MICS)]).astype(np.float32)


def process(noise, title, snr_db=10.0):
    stage = next(item for item in STAGES if item.title == title)
    return Cabin(noise, {"wiener": wiener, "neural": lambda wave: wave}, snr_db).process(stage, make_speech(silence=0), 1)


@pytest.mark.parametrize("stage", STAGES, ids=lambda stage: stage.title)
def test_every_stage_keeps_the_length(noise, stage):
    assert process(noise, stage.title).size == make_speech(silence=0).size


def test_first_stage_only_sets_the_level(noise):
    wave, original = process(noise, "原始语音"), make_speech(silence=0)
    assert np.corrcoef(wave, original)[0, 1] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("snr_db", [0.0, 15.0])
def test_noise_level_matches_the_setting(noise, snr_db):
    reference, noisy = process(noise, "只过高通滤波"), process(noise, "车内噪声，单麦", snr_db)
    scale = (noisy @ reference) / (reference @ reference)
    assert band_level(scale * reference) - band_level(noisy - scale * reference) == pytest.approx(snr_db, abs=1)


def test_array_suppresses_directional_noise(noise):
    context = cabin._CONTEXT
    assert band_level(noise[0, context:]) - band_level(beamform(noise, context)) > 10


def test_wiener_lowers_the_noise_floor_and_keeps_the_speech():
    speech = np.pad(make_speech(silence=0), cabin._PAD)
    noisy = speech + np.random.default_rng(0).normal(0, 0.01, speech.size)
    cleaned, quiet = wiener(noisy), slice(1600, cabin._PAD - 1600)
    assert band_level(noisy[quiet]) - band_level(cleaned[quiet]) > 10
    voiced = slice(cabin._PAD, -cabin._PAD)
    assert np.corrcoef(cleaned[voiced], speech[voiced])[0, 1] > 0.95


def test_run_only_uses_the_models_the_judge_already_loaded(noise, store, monkeypatch):
    """再加载一份会占满显存，慢到跑不完。"""
    audio = io.BytesIO()
    sf.write(audio, make_speech(), RATE, format="FLAC")
    judge = Judge(store, FakeEncoder(), {name: FakeDetector(1.0) for name in ANTI_SPOOF})
    for name, fake in (("Judge", lambda _store: judge), ("load_noise", lambda: noise),
                       ("NeuralDenoiser", lambda: lambda wave: wave),
                       ("subset", lambda log: pd.DataFrame({"flac": [audio.getvalue()] * 4, "label": list("0011")}))):
        monkeypatch.setattr(cabin, name, fake)
    own, public = cabin.run(store, log=lambda _text: None)
    assert own.empty and len(public) == len(STAGES) * len(ANTI_SPOOF)
    assert (public["等错误率"] == 0.5).all()  # 假模型给所有语音同一个分数
