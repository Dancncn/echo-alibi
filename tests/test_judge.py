import numpy as np
import pytest

from conftest import RATE, FakeDetector, FakeEncoder, make_speech
from echo_alibi import judge as judging
from echo_alibi.judge import BLOCK, CONFIRM, OK, PASS, PRIMARY, UNSURE, Judge, Thresholds, decide
from echo_alibi.scorers import GATES, REPLAY, ModelMissing
from echo_alibi.store import ENROLL, TRIAL

LIMITS = Thresholds(speaker=0.5, risk=dict.fromkeys(GATES, 10.0) | {"aasist": 0.0}, block=dict.fromkeys(GATES, 20.0))


def judge(store, enrolled=True, encoder=None, **detectors):
    if enrolled:
        store.add(make_speech(), RATE, ENROLL)
    values = dict.fromkeys(GATES, FakeDetector(-99.0)) | {"aasist": FakeDetector(99.0)} | {
        PRIMARY if name == "primary" else name: item for name, item in detectors.items()}
    return Judge(store, encoder or FakeEncoder(), values)


@pytest.mark.parametrize("similarity, risk, expected, word", [
    (0.8, 1.0, PASS, "通过"),
    (0.8, 10.0, CONFIRM, "合成"),
    (0.8, 20.0, BLOCK, "合成"),
    (0.2, 1.0, CONFIRM, "声纹"),
    (None, 1.0, UNSURE, "声纹"),
    (0.8, None, UNSURE, "防伪"),
])
def test_decision_table(similarity, risk, expected, word):
    decision, reason = decide(similarity, dict.fromkeys(GATES, 1.0) | {PRIMARY: risk, "aasist": 99.0}, LIMITS)
    assert decision == expected and word in reason


@pytest.mark.parametrize("synthetic, played, expected, words", [
    (-5.0, -5.0, PASS, "声纹和防伪都通过"),
    (-5.0, 1.0, CONFIRM, "疑似音箱播放"),
    (1.0, 1.0, CONFIRM, "疑似合成语音、疑似音箱播放"),
    (-5.0, 9.0, BLOCK, "疑似音箱播放"),
    (-5.0, None, UNSURE, "没有防伪分"),
])
def test_either_risk_is_enough_to_stop_the_command(monkeypatch, synthetic, played, expected, words):
    monkeypatch.setattr(judging, "GATES", ("robust", REPLAY))
    limits = Thresholds(risk={"robust": 0.0, REPLAY: 0.0}, block={"robust": 5.0, REPLAY: 5.0})
    assert decide(0.9, {"robust": synthetic, REPLAY: played}, limits) == (expected, words)


def test_clean_sample_passes_and_reports_every_score(store):
    verdict = judge(store).score(make_speech(), RATE)
    assert (verdict.status, verdict.decision) == (OK, PASS)
    assert verdict.similarity == pytest.approx(1.0)
    assert set(verdict.ms) == {"ecapa", *GATES, "aasist"}


def test_without_enrolment_risk_is_still_reported(store):
    verdict = judge(store, enrolled=False).score(make_speech(), RATE)
    assert (verdict.status, verdict.decision) == ("未注册", UNSURE)
    assert verdict.risk[PRIMARY] == -99.0


def test_missing_weights_and_crashes_are_reported_not_raised(store):
    lost = judge(store, primary=FakeDetector(error=ModelMissing("缺少权重"))).score(make_speech(), RATE)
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
    subject = judge(store, primary=FakeDetector(-50.0))
    row = store.add(make_speech(seed=2), RATE, TRIAL, "A")
    assert subject.score_sample(row).decision == PASS
    calls = subject.encoder.calls
    Thresholds(speaker=0.5, risk={PRIMARY: -60.0, "aasist": 0.0}).save(store.root)
    assert subject.score_sample(row).decision == CONFIRM
    assert subject.encoder.calls == calls


def test_temporary_failures_are_not_cached(store):
    detector = FakeDetector(error=ModelMissing("缺少权重"))
    subject = judge(store, primary=detector)
    row = store.add(make_speech(seed=2), RATE, TRIAL, "A")
    assert subject.score_sample(row).status == "缺少权重"
    detector.error = None
    assert subject.score_sample(row).status == OK


def test_thresholds_round_trip(tmp_path):
    LIMITS.save(tmp_path)
    loaded = Thresholds.load(tmp_path)
    assert loaded.speaker == 0.5 and loaded.risk | LIMITS.risk == loaded.risk and loaded.block | LIMITS.block == loaded.block
    assert loaded.risk["xlsr-sls"] == Thresholds().risk["xlsr-sls"]  # 旧文件里没有的模型用初始值
    assert "未校准" in Thresholds.load(tmp_path / "empty").risk_origin
