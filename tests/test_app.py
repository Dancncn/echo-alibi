from conftest import FakeDetector, FakeEncoder
from echo_alibi.app import _clean, _lines, _prompt, build
from echo_alibi.judge import Judge
from echo_alibi.scorers import ANTI_SPOOF


def test_page_builds(store):
    assert build(store, Judge(store, FakeEncoder(), {name: FakeDetector() for name in ANTI_SPOOF}))


def test_punctuation_does_not_create_a_second_phrase():
    assert _clean(["打开车窗。", " 打开车窗 ", "", "打开雨刷！"]) == ["打开车窗", "打开雨刷"]


def test_fixed_scripts_ignore_the_phrase_picker():
    assert _lines("克隆参考", ["打开车窗"]) != ["打开车窗"]
    assert _prompt("A 本人原声", ["打开车窗", "打开雨刷"]) == "轮流说：**打开车窗**、**打开雨刷**"
    assert _prompt("A 本人原声", []) == "先选一句口令"
