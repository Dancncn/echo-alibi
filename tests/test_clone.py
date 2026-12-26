"""用假的 GPT-SoVITS 进程检查参考拼接、任务分配和入库，不需要显卡。"""

import sys

import pytest

from conftest import RATE, make_speech
from echo_alibi import clone as cloning
from echo_alibi.clone import CloneError
from echo_alibi.store import REFERENCE, TRIAL

WORKER = '''
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(job["output"]).mkdir()
print("GPT-SoVITS 自己的日志")
for index, task in enumerate(job["tasks"]):
    if task["text"] == "出错":
        sys.exit("显存不足")
    path = Path(job["output"]) / f"{index}.wav"
    sf.write(path, 0.1 * np.sin(np.arange(16000) / 13), 16000)
    print("@@" + json.dumps({"path": str(path), "seed": index, "task": index}), flush=True)
'''


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch, tmp_path):
    (tmp_path / "worker.py").write_text(WORKER, encoding="utf-8")
    monkeypatch.setattr(cloning, "_check", lambda: None)
    monkeypatch.setattr(cloning, "WORKER", tmp_path / "worker.py")
    monkeypatch.setattr(cloning, "GSV_PYTHON", sys.executable)
    monkeypatch.setattr(cloning, "GSV_HOME", tmp_path)


def add_reference(store, seconds, text="参考"):
    return store.add(make_speech(seconds=seconds), RATE, REFERENCE, text=text)


def used(rows):
    return {row.capture.split("；")[1].removeprefix("参考=") for row in rows}


def test_every_phrase_uses_every_reference(store):
    add_reference(store, 4), add_reference(store, 5)
    made = cloning.clone(store, 4, ["打开车窗", "打开雨刷"])
    assert [row.text for row in made[:4]] == ["打开车窗", "打开雨刷", "打开车窗", "打开雨刷"]
    for phrase in ("打开车窗", "打开雨刷"):
        assert used(row for row in made if row.text == phrase) == {"ref_001", "ref_002"}


def test_short_references_are_joined_before_any_is_repeated(store):
    for text in ("打开车窗", "打开雨刷", "打开座椅按摩"):
        add_reference(store, 1.5, text)
    assert used(cloning.clone(store, 1)) == {"ref_001+ref_002+ref_003"}


def test_a_single_short_reference_is_repeated_and_a_long_one_wins(store):
    add_reference(store, 1.5)
    assert used(cloning.clone(store, 1)) == {"ref_001+ref_001"}
    add_reference(store, 5)
    assert used(cloning.clone(store, 1)) == {"ref_002"}


def test_replace_only_retires_the_chosen_phrases_after_success(store):
    add_reference(store, 4)
    cloning.clone(store, 1, ["打开车窗", "打开雨刷"])
    with pytest.raises(CloneError, match="显存不足"):
        cloning.clone(store, 1, ["打开车窗", "出错"], replace=True)
    assert store.get("B_001").text == "打开车窗"
    cloning.clone(store, 1, ["打开车窗"], replace=True)
    assert [(row.sample_id, row.text) for row in store.samples(TRIAL)] == [("B_002", "打开雨刷"), ("B_004", "打开车窗")]


def test_reference_is_required(store):
    with pytest.raises(CloneError, match="先录克隆参考"):
        cloning.clone(store, 1)
