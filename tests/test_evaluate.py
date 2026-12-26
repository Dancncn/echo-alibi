import json

import numpy as np
import pandas as pd
import pytest

from conftest import RATE, FakeDetector, FakeEncoder, make_speech
from echo_alibi import dashboard, evaluate
from echo_alibi.dashboard import NO, PENDING, UNCLEAR, YES, Rate, answer, scenes
from echo_alibi.judge import PRIMARY, Judge, Thresholds
from echo_alibi.scorers import ANTI_SPOOF, GATES, REPLAY
from echo_alibi.store import ENROLL, SHOW, TRIAL, TUNE

LIMITS = Thresholds(speaker=0.5, risk=dict.fromkeys(ANTI_SPOOF, 0.0) | {PRIMARY: 10.0, REPLAY: 10.0})


def table(split=SHOW, **groups):
    """groups 形如 B=[(相似度, 合成风险), ...]，可以再加第三个数：回放风险。"""
    rows = [{"sample_id": f"{group}_{index:03d}", "group": group, "split": split, "stage": "raw", "similarity": s,
             **{f"risk_{name}": r if name == PRIMARY else -r for name in ANTI_SPOOF},
             f"risk_{REPLAY}": played[0] if played else -99.0, "decision": ""}
            for group, values in groups.items() for index, (s, r, *played) in enumerate(values)]
    return pd.DataFrame(rows, columns=["sample_id", "group", "split", "stage", "similarity", "decision",
                                       *(f"risk_{name}" for name in (*ANTI_SPOOF, REPLAY))])


CAUGHT, MISSED, REAL, BLAMED = (0.8, 15.0), (0.8, 5.0), (0.8, 1.0), (0.8, 15.0)


@pytest.mark.parametrize("groups, state, words", [
    ({}, PENDING, ["D 克隆重录还差 10 条", "E 本人现场还差 10 条", "A 本人原声还差 10 条"]),
    ({"B": [CAUGHT] * 50, "A": [REAL] * 50}, PENDING, ["读文件时已经拦得住", "D 克隆重录还差 10 条"]),
    ({"B": [MISSED] * 30 + [CAUGHT] * 10}, NO, ["25%（10/40）", "真人误伤还没测", "放行 75%", "E 本人现场还差 10 条"]),
    ({"B": [CAUGHT] * 40}, PENDING, ["A 本人原声还差 10 条"]),
    ({"D": [CAUGHT] * 50, "E": [REAL] * 50}, YES, ["100%（50/50）", "只对这套设备"]),
    ({"D": [MISSED] * 30 + [CAUGHT] * 20, "E": [REAL] * 50}, NO, ["40%（20/50）"]),
    ({"D": [CAUGHT] * 50, "E": [REAL] * 25 + [BLAMED] * 25}, NO, ["误伤了 50%（25/50）"]),
    ({"D": [CAUGHT] * 12, "E": [REAL] * 12}, UNCLEAR, ["多录一些"]),
])
def test_dashboard_answer(groups, state, words):
    result, _title, text = answer(scenes(table(**groups), LIMITS), enrolled=True)
    assert result == state and all(word in text for word in words), text


def test_clones_that_fail_the_voiceprint_do_not_count_as_blocked():
    use = scenes(table(D=[(0.1, 15.0)] * 40 + [MISSED] * 5, E=[REAL] * 40), LIMITS)[1]
    assert (use.fooled, use.blocked, use.passed) == (Rate(5, 45), Rate(0, 5), Rate(5, 45))
    assert use.state == PENDING and "骗过声纹的攻击只有 5 条" in use.missing[0]


def test_replay_risk_counts_except_when_both_sides_were_played(monkeypatch):
    monkeypatch.setattr(dashboard, "_SCENES", [
        (name, about, fake, real, gates if name == "重录对照" else (PRIMARY, REPLAY))
        for name, about, fake, real, gates in dashboard._SCENES])
    replayed, live = (0.8, 1.0, 15.0), (0.8, 1.0, -15.0)
    _file, use, stolen, control = scenes(table(C=[replayed] * 20, D=[(0.8, 15.0, 15.0)] * 20, E=[live] * 20), LIMITS)
    assert use.blocked == stolen.blocked == Rate(20, 20) and use.hurt == stolen.hurt == Rate(0, 20)
    assert control.hurt == Rate(0, 20)  # C 也经过音箱，不能算误伤；这里只比较能否认出合成


def test_phrases_are_counted_separately():
    rows = table(A=[REAL, BLAMED], B=[CAUGHT, MISSED, (0.1, 15.0)])
    rows["text"] = ["打开车窗", "打开雨刷", "打开车窗", "打开雨刷", "打开雨刷"]
    counts = evaluate.by_phrase(rows, LIMITS).set_index(["phrase", "group"])
    assert counts.loc[("打开车窗", "A"), "flagged"] == 0 and counts.loc[("打开雨刷", "A"), "flagged"] == 1
    assert counts.loc[("打开雨刷", "B"), ["n", "voice_pass", "caught"]].tolist() == [2, 1, 0]
    assert len(evaluate.by_phrase(pd.DataFrame(), LIMITS)) == 0


def test_no_enrolment_means_no_answer():
    assert answer(scenes(table(), LIMITS), enrolled=False)[0] == PENDING


def test_wilson_interval():
    low, high = Rate(50, 50).interval
    assert low == pytest.approx(0.929, abs=0.002) and high == 1.0


def test_tuning_uses_only_its_own_samples_and_then_excludes_them(monkeypatch):
    monkeypatch.setattr(evaluate, "trained_limits", lambda _kind: {})
    tune_rows = table(TUNE, A=[(0.9, 1.0)] * 8, B=[(0.7, 9.0)] * 8, F=[(0.1, 1.0)] * 8)
    show_rows = table(SHOW, A=[(0.9, 99.0)] * 8, B=[(0.7, -99.0)] * 8)
    both = pd.concat([tune_rows, show_rows], ignore_index=True)
    limits, notes = evaluate.tune(both, Thresholds())
    assert notes == [] and limits.tuned
    assert limits.risk[PRIMARY] == pytest.approx(5.0) and limits.speaker == pytest.approx(0.5)
    assert set(evaluate.counted(both, limits)["split"]) == {SHOW}
    assert len(evaluate.counted(both, Thresholds())) == len(both)


def test_a_few_recordings_do_not_move_the_trained_thresholds(monkeypatch):
    monkeypatch.setattr(evaluate, "trained_limits", lambda _kind: {PRIMARY: 1.0})
    limits, notes = evaluate.tune(table(TUNE, A=[(0.9, 1.0)] * 8, B=[(0.7, 9.0)] * 8, F=[(0.1, 1.0)] * 8), Thresholds())
    assert limits.risk == Thresholds().risk and limits.speaker == pytest.approx(0.5) and "防伪阈值未改" in notes[0]


def test_too_few_samples_leave_thresholds_alone():
    limits, notes = evaluate.tune(table(TUNE, A=[REAL] * 3), Thresholds())
    assert limits == Thresholds() and len(notes) == 2


def test_miss_rate_is_reported_before_the_real_voice_side_is_ready():
    summary = evaluate.summarise(table(B=[CAUGHT] * 9 + [MISSED], A=[REAL] * 2), LIMITS)
    row = summary[(summary["comparison"] == "读文件") & (summary["model"] == PRIMARY)].iloc[0]
    assert row["status"] == "待测" and row["miss"] == pytest.approx(0.1) and pd.isna(row["false_alarm"])


def test_batch_writes_reviewable_outputs_even_with_missing_groups(store, tmp_path):
    store.add(make_speech(), RATE, ENROLL)
    for seed in range(6):
        for group in "AB":
            store.add(make_speech(seed=seed), RATE, TRIAL, group)
    judge = Judge(store, FakeEncoder(), dict.fromkeys(GATES, FakeDetector(3.0)) | {"aasist": FakeDetector(1.0)})
    folder = evaluate.run(store, judge, out=tmp_path / "out")
    assert {path.name for path in folder.iterdir()} == {"scores.csv", "summary.csv", "phrases.csv", "run.json", "figure.png",
                                                       "figure.svg"}
    scores = pd.read_csv(folder / "scores.csv")
    assert len(scores) == 6 * 5 * 2 and scores["sha256"].str.len().eq(64).all()
    summary = pd.read_csv(folder / "summary.csv").set_index(["comparison", "model"])
    assert summary.loc[("读文件", PRIMARY), "status"] == "已测"
    assert summary.loc[("真实重录", PRIMARY), "status"] == "待测"
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert record["counts"]["A/展示"] == 4 and record["thresholds"]["speaker"] == 0.25


def test_dashboard_renders_from_empty_to_populated(store):
    judge = Judge(store, FakeEncoder(), dict.fromkeys(GATES, FakeDetector(15.0)) | {"aasist": FakeDetector(1.0)})
    assert "还不能判断" in dashboard.render(store, judge)
    store.add(make_speech(), RATE, ENROLL)
    store.add(make_speech(seed=1), RATE, TRIAL, "B")
    page = dashboard.render(store, judge)
    assert page.count("<circle") == 1 and "B_001" in page and "100%" in page and "按口令看" not in page
    store.add(make_speech(seed=2), RATE, TRIAL, "A", text="打开<车窗>")
    page = dashboard.render(store, judge)
    assert "按口令看" in page and "打开&lt;车窗&gt;" in page and "<车窗>" not in page
