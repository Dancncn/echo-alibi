import pytest

from conftest import RATE, make_speech
from echo_alibi.store import ENROLL, TRIAL, TUNE, Store


def add(store, group, source=None):
    return store.add(make_speech(), RATE, TRIAL, group, source=source)


def test_replay_shares_number_and_split_with_its_source(store):
    for _ in range(4):
        original = add(store, "A")
        replay = add(store, "C", source=original)
        assert (replay.pair, replay.split) == (original.pair, original.split)
    splits = {row.pair: row.split for row in store.samples(group="A")}
    assert splits == {"001": "展示", "002": "展示", "003": TUNE, "004": "展示"}


def test_rotating_phrases_gives_each_phrase_its_own_tuning_samples(store):
    """回归：按编号分组时，三句口令轮流录会让其中一句全部落进“调阈值”。"""
    for _ in range(3):
        for text in ("打开后备厢", "打开车窗", "打开雨刷"):
            store.add(make_speech(), RATE, TRIAL, "A", text=text)
    tuned = [row.text for row in store.samples(group="A") if row.split == TUNE]
    assert sorted(tuned) == sorted(["打开后备厢", "打开车窗", "打开雨刷"])


def test_replay_needs_the_right_source(store):
    clone = add(store, "B")
    with pytest.raises(ValueError):
        add(store, "C")
    with pytest.raises(ValueError):
        add(store, "C", source=clone)


def test_manifest_survives_reload_and_opens_in_excel(store):
    row = store.add(make_speech(), RATE, TRIAL, "F", speaker="张三", capture="麦克风=测试")
    assert Store(store.root).get(row.sample_id) == row
    assert store.manifest.read_bytes().startswith(b"\xef\xbb\xbf")
    assert store.file(row).is_file()


def test_pending_replays_alternate_and_shrink(store):
    first, second = add(store, "A"), add(store, "B")
    add(store, "A")
    assert [row.sample_id for row in store.pending_replays()] == ["A_001", "B_001", "A_002"]
    add(store, "C", source=first)
    add(store, "D", source=second)
    assert [row.sample_id for row in store.pending_replays()] == ["A_002"]


def test_removal_is_recoverable_and_numbers_are_not_reused(store):
    original = add(store, "A")
    add(store, "C", source=original)
    assert store.remove("A_001") == ["A_001", "C_001"]
    assert store.samples() == []
    assert {path.name for path in store.trash.iterdir()} == {"A_001.wav", "C_001.wav"}
    assert add(store, "A").sample_id == "A_002"


def test_replacing_clones_also_retires_their_replays(store):
    for _ in range(2):
        add(store, "D", source=add(store, "B"))
    kept = add(store, "B")
    assert store.remove("B_001", "B_002") == ["B_001", "D_001", "B_002", "D_002"]
    assert store.samples() == [kept]


def test_enrolment_has_no_group_or_split(store):
    row = store.add(make_speech(), RATE, ENROLL)
    assert (row.sample_id, row.group, row.split) == ("enroll_001", "", "")
