import io
import zipfile

import numpy as np
import pytest
import soundfile as sf

from conftest import RATE, FakeDetector, make_speech
from echo_alibi import attacks
from echo_alibi.attacks import LIVE, REPLAYED, TTS_REPLAYED, Item, car, score, summarise
from echo_alibi.judge import PRIMARY, Thresholds
from echo_alibi.scorers import ANTI_SPOOF


def wav(channels: int = 1, seed: int = 0) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.tile(make_speech(seed=seed)[:, None], channels), RATE, format="WAV")
    return buffer.getvalue()


@pytest.fixture
def remasc_zip(tmp_path):
    """按 ReMASC 自带 readme 里的 9 列格式造一个小压缩包。"""
    rows = ["101,1,7,4,-1,1,-1,-1,2.0", "102,2,7,4,21,-1,-1,1,2.0", "103,3,7,4,1,2,4,3,2.0", "104,3,0,4,0,3,5,2,2.0",
            "105,2,7,1,1,-1,-1,1,2.0", "106,2,7,4,21,-1,-1,1,2.0"]
    path = tmp_path / "remasc.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("set/meta.csv", "\n".join(rows))
        for name in ("101", "102", "103", "104", "105"):  # 106 在清单里但没有音频
            archive.writestr(f"set/audio/{name}.wav", wav(channels=4))
    return path


def test_remasc_kinds_come_from_the_metadata(remasc_zip):
    kinds = {item.item_id: item.kind for item in car(remasc_zip)}
    assert kinds == {"102": LIVE, "103": REPLAYED, "104": TTS_REPLAYED}


def test_remasc_sampling_is_limited(remasc_zip):
    assert car(remasc_zip, per_kind=0) == []


class ByLoudness:
    """用文件里第二个说话人标记区分声纹：这里只需要同一个人向量相同。"""

    def embed(self, _wave):
        return np.array([1.0, 0.0], dtype=np.float32)


def items(live: int, replayed: int) -> list[Item]:
    return [Item(f"L{n}", LIVE, "M1", f"S{n}", wav(seed=n)) for n in range(live)] + [
        Item(f"R{n}", REPLAYED, "M1", "E1/P1/R1", wav(seed=n)) for n in range(replayed)]


def detectors(value: float) -> dict:
    return {name: FakeDetector(value) for name in ANTI_SPOOF}


def test_enrolment_clips_are_not_tested_again():
    table = score(items(live=8, replayed=3), detectors(-5.0), ByLoudness())
    assert table["kind"].tolist() == [LIVE] * 3 + [REPLAYED] * 3
    gates, _ = summarise(table, Thresholds())
    assert gates.set_index("语音").loc[REPLAYED, "两关后放行"] == "100%（3/3）"


def test_flagged_replays_do_not_get_through():
    table = score(items(live=8, replayed=3), detectors(Thresholds().risk[PRIMARY] + 1), ByLoudness())
    gates = summarise(table, Thresholds())[0].set_index("语音")
    assert gates.loc[REPLAYED, "防伪拦下"] == "100%（3/3）" and gates.loc[REPLAYED, "两关后放行"] == "0%（0/3）"


def test_clips_can_be_cut_to_command_length():
    lengths = []

    class Spy(FakeDetector):
        def risk(self, wave):
            lengths.append(wave.size)
            return 0.0

    score(items(live=2, replayed=1), {name: Spy() for name in ANTI_SPOOF}, seconds=0.5)
    assert set(lengths) == {RATE // 2}


def test_too_few_clips_to_enrol():
    with pytest.raises(ValueError, match="不够注册"):
        score(items(live=attacks.ENROLL_CLIPS - 1, replayed=1), detectors(0.0), ByLoudness())
