import numpy as np
import pytest

from conftest import RATE, make_speech
from echo_alibi.audio import prepare
from echo_alibi.channel import SNR_DB, STAGES, simulate
from echo_alibi.recorder import MIN_ENVELOPE_MATCH, envelope_match, playback_wave


@pytest.mark.parametrize("stage", STAGES)
def test_simulation_is_repeatable_and_usable(stage):
    wave = make_speech()
    first, second = simulate(stage, wave, 7), simulate(stage, wave, 7)
    assert np.array_equal(first, second)
    assert prepare(first, RATE).voiced_s > 0.8


def test_each_stage_changes_the_signal():
    wave = make_speech()
    for stage in STAGES:
        same = np.array_equal(simulate(stage, wave, 1)[: wave.size], wave)
        assert same == (stage == "raw")


def test_noise_level_matches_the_setting():
    clip = prepare(simulate("noise", make_speech(), 3), RATE)
    assert clip.snr_db == pytest.approx(SNR_DB, abs=2)


def test_playback_level_is_the_same_for_loud_and_quiet_originals():
    loud, quiet = (playback_wave(make_speech(level=level), RATE, 48_000) for level in (0.2, 0.02))
    assert np.sqrt(np.mean(loud**2)) == pytest.approx(np.sqrt(np.mean(quiet**2)), rel=0.02)


def test_replay_check_accepts_the_same_phrase_and_rejects_other_sound():
    speech = make_speech(silence=0.0)
    through_room = simulate("all", np.concatenate([np.zeros(RATE), speech, np.zeros(RATE)]), 5)
    assert envelope_match(speech, through_room) > MIN_ENVELOPE_MATCH
    hum = np.random.default_rng(0).normal(0, 0.05, 3 * RATE)
    assert envelope_match(speech, hum) < MIN_ENVELOPE_MATCH
