import numpy as np
import pytest

from conftest import RATE, FakeDetector, FakeEncoder, make_speech
from echo_alibi.judge import CONFIRM, OK, PASS, PRIMARY, UNSURE, Judge, Thresholds, decide
from echo_alibi.scorers import ModelMissing
from echo_alibi.store import ENROLL, TRIAL

LIMITS = Thresholds(speaker=0.5, risk={PRIMARY: 10.0, "aasist": 0.0})


def judge(store, enrolled=True, encoder=None, **detectors):
    if enrolled:
        store.add(make_speech(), RATE, ENROLL)
    values = {PRIMARY: FakeDetector(1.0), "aasist": FakeDetector(99.0)} | {
        name.replace("_", "-"): item for name, item in detectors.items()}
    return Judge(store, encoder or FakeEncoder(), values)


@pytest.mark.parametrize("similarity, risk, expected, word", [
    (0.8, 1.0, PASS, "通过"),
    (0.8, 10.0, CONFIRM, "合成"),
    (0.2, 1.0, CONFIRM, "声纹"),
    (None, 1.0, UNSURE, "声纹"),
    (0.8, None, UNSURE, "防伪"),
])
def test_decision_table(similarity, risk, expected, word):
    decision, reason = decide(similarity, {PRIMARY: risk, "aasist": 99.0}, LIMITS)
    assert decision == expected and word in reason


def test_clean_sample_passes_and_reports_every_score(store):
    verdict = judge(store).score(make_speech(), RATE)
    assert (verdict.status, verdict.decision) == (OK, PASS)
    assert verdict.similarity == pytest.approx(1.0)
    assert set(verdict.ms) == {"ecapa", PRIMARY, "aasist"}


def test_without_enrolment_risk_is_still_reported(store):
    verdict = judge(store, enrolled=False).score(make_speech(), RATE)
    assert (verdict.status, verdict.decision) == ("未注册", UNSURE)
    assert verdict.risk[PRIMARY] == 1.0


def test_missing_weights_and_crashes_are_reported_not_raised(store):
    lost = judge(store, spectra_aasist=FakeDetector(error=ModelMissing("缺少权重"))).score(make_speech(), RATE)
    assert (lost.status, lost.decision) == ("缺少权重", UNSURE)
    crashed = judge(store, enrolled=False, aasist=FakeDetector(error=RuntimeError("boom")))
    crashed.store.add(make_speech(), RATE, ENROLL)
    verdict = crashed.score(make_speech(), RATE)
    assert verdict.status == "推理失败" and "boom" in verdict.detail
    assert verdict.decision == PASS  # AASIST 只作参考，不影响判定


def test_bad_audio_is_reported(store, tmp_path):
    verdict = judge(store).score(np.zeros(RATE, np.float32), RATE)
    assert (verdict.status, verdict.decision) == ("音频无效", UNSURE)
    assert judge(store).score_file(tmp_path / "nope.wav").status == "音频无效"


def test_voiceprint_is_cached_until_enrolment_changes(store):
    encoder = FakeEncoder()
    subject = judge(store, encoder=encoder)
    subject.score(make_speech(), RATE)
    subject.score(make_speech(), RATE)
    assert encoder.calls == 3  # 注册 1 次 + 测试 2 次
    store.add(make_speech(seed=1), RATE, ENROLL)
    subject.score(make_speech(), RATE)
    assert encoder.calls == 5  # 只算新注册的那条 + 测试 1 次


def test_stored_samples_are_measured_once_but_follow_new_thresholds(store):
    subject = judge(store, spectra_aasist=FakeDetector(0.5))
    row = store.add(make_speech(seed=2), RATE, TRIAL, "A")
    assert subject.score_sample(row).decision == PASS
    calls = subject.encoder.calls
    Thresholds(speaker=0.5, risk={PRIMARY: 0.4, "aasist": 0.0}).save(store.root)
    assert subject.score_sample(row).decision == CONFIRM
    assert subject.encoder.calls == calls


def test_temporary_failures_are_not_cached(store):
    detector = FakeDetector(error=ModelMissing("缺少权重"))
    subject = judge(store, spectra_aasist=detector)
    row = store.add(make_speech(seed=2), RATE, TRIAL, "A")
    assert subject.score_sample(row).status == "缺少权重"
    detector.error = None
    assert subject.score_sample(row).status == OK


def test_thresholds_round_trip(tmp_path):
    LIMITS.save(tmp_path)
    assert Thresholds.load(tmp_path) == LIMITS
    assert "未校准" in Thresholds.load(tmp_path / "empty").risk_origin
