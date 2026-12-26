import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf

from conftest import RATE, FakeDetector, make_speech
from echo_alibi import attacks
from echo_alibi.attacks import (CAR_AUDIO, DRIVING, ENROLL_CLIPS, LIVE, OWN_CLONE, OWN_REAL, PARKED, PORTABLE, REPLAYED,
                                TTS_REPLAYED, Archive, Item, car, own_voice, score, summarise)
from echo_alibi.channel import Chain
from echo_alibi.judge import PRIMARY, Thresholds
from echo_alibi.scorers import ANTI_SPOOF
from echo_alibi.store import ENROLL, TRIAL


def wav(channels: int = 1, seed: int = 0) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.tile(make_speech(seed=seed)[:, None], channels), RATE, format="WAV")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def remasc_zip(tmp_path_factory):
    """按 ReMASC 自带 readme 的 9 列格式造一个小数据包：两位车主，各有停车、行驶和回放。"""
    rows, number = [], 100
    for speaker in ("7", "8"):
        for tail, count in (("4,11,-1,-1,1", 8), ("4,21,-1,-1,1", 3), ("4,0,1,5,1", 3), ("4,1,2,4,1", 3)):
            for _ in range(count):
                number += 1
                speech = "2" if ",-1,-1," in tail else "3"
                rows.append(f"{number},{speech},{speaker},{tail},2.0")
    rows += ["900,3,0,4,0,3,5,1,2.0", "901,1,7,4,-1,1,-1,-1,2.0", "902,2,7,1,1,-1,-1,1,2.0", "903,2,7,4,21,-1,-1,1,2.0"]
    path = tmp_path_factory.mktemp("remasc") / "remasc.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for part in ("core", "complete"):  # 真实数据包里 complete 会重复 core 的内容
            archive.writestr(f"{part}/meta.csv", "\n".join(rows))
        for row in rows[:-1]:  # 903 在清单里但没有音频
            archive.writestr(f"complete/data/{row.split(',')[0]}.wav", wav(channels=4, seed=int(row.split(",")[0])))
        archive.writestr("complete/unused.bin", np.random.default_rng(0).bytes(3_000_000))
    return path


def test_car_sampling_is_stratified_and_keeps_enrolment_apart(remasc_zip):
    items = car(remasc_zip, owners=2, each=2)
    tested = [(item.speaker, item.kind) for item in items if not item.enrol]
    for owner in ("7@1", "8@1"):
        assert sum(item.enrol and item.kind == PARKED for item in items if item.speaker == owner) == ENROLL_CLIPS
        for kind in (PARKED, DRIVING, CAR_AUDIO, PORTABLE):
            assert tested.count((owner, kind)) == 2
    assert tested.count(("", TTS_REPLAYED)) == 1
    assert len({item.item_id for item in items}) == len(items)


def serve(path, mode: str):
    body, sent = path.read_bytes(), []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if mode == "expired":
                return self.send_error(403)
            start, end = 0, len(body)
            if mode == "range":
                first, last = self.headers["Range"].removeprefix("bytes=").split("-")
                start, end = int(first), min(int(last) + 1, len(body))
            self.send_response(206 if mode == "range" else 200)
            if mode == "range":
                self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")
            self.send_header("Content-Length", str(end - start))
            self.end_headers()
            sent.append(end - start)
            self.wfile.write(body[start:end])

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/remasc.zip?signature=x", sent


def test_download_link_gives_the_same_clips_without_the_whole_archive(remasc_zip):
    server, url, sent = serve(remasc_zip, "range")
    try:
        assert car(url, owners=2, each=2) == car(remasc_zip, owners=2, each=2)
    finally:
        server.shutdown()
    assert sum(sent) < remasc_zip.stat().st_size / 2


@pytest.mark.parametrize("mode, message", [("expired", "重新复制"), ("whole", "不支持分段读取")])
def test_unusable_links_say_what_to_do(remasc_zip, mode, message):
    server, url, _ = serve(remasc_zip, mode)
    try:
        with pytest.raises(RuntimeError, match=message):
            Archive(url)
    finally:
        server.shutdown()


class SameVoice:
    def embed(self, _wave):
        return np.array([1.0, 0.0], dtype=np.float32)


def items(live: int, replayed: int) -> list[Item]:
    return [Item(f"L{n}", LIVE, "M1", f"S{n}", wav(seed=n), n < ENROLL_CLIPS) for n in range(live)] + [
        Item(f"R{n}", REPLAYED, "M1", "E1/P1/R1", wav(seed=n)) for n in range(replayed)]


def detectors(value: float) -> dict:
    return {name: FakeDetector(value) for name in ANTI_SPOOF}


def test_enrolment_clips_are_not_tested_again():
    table = score(items(live=8, replayed=3), detectors(-5.0), SameVoice())
    assert table["kind"].tolist() == [LIVE] * 3 + [REPLAYED] * 3
    assert summarise(table, Thresholds())[0].set_index("语音").loc[REPLAYED, "两关后放行"] == "100%（3/3）"


def test_flagged_replays_do_not_get_through():
    table = score(items(live=8, replayed=3), detectors(Thresholds().risk[PRIMARY] + 1), SameVoice())
    gates = summarise(table, Thresholds())[0].set_index("语音")
    assert gates.loc[REPLAYED, "防伪拦下"] == "100%（3/3）" and gates.loc[REPLAYED, "两关后放行"] == "0%（0/3）"


def test_rejected_and_unenrolled_clips_are_reported():
    silent = io.BytesIO()
    sf.write(silent, np.zeros(RATE), RATE, format="WAV")
    table = score([Item("a", LIVE, "M2", "", wav()), Item("b", LIVE, "M2", "", silent.getvalue()),
                   Item("c", TTS_REPLAYED, "", "", wav())], detectors(0.0), SameVoice())
    gates = summarise(table, Thresholds())[0].set_index("语音")
    assert gates.loc[LIVE, ["条数", "拒收", "通过声纹"]].tolist() == [1, 1, "不适用"]


def test_clips_can_be_cut_to_command_length():
    lengths = []

    class Spy(FakeDetector):
        def risk(self, wave):
            lengths.append(wave.size)
            return 0.0

    score(items(live=6, replayed=1), {name: Spy() for name in ANTI_SPOOF}, seconds=0.5)
    assert set(lengths) == {RATE // 2}


def test_own_voice_goes_through_every_device(store):
    chains = [Chain(name, np.eye(1, 800, dtype=np.float32)[0], 40.0) for name in ("d1", "d2", "d3")]
    assert own_voice(store, detectors(0.0), SameVoice(), chains).empty
    store.add(make_speech(), RATE, ENROLL)
    store.add(make_speech(seed=1), RATE, TRIAL, "A")
    store.add(make_speech(seed=2), RATE, TRIAL, "B")
    table = own_voice(store, detectors(9.0), SameVoice(), chains)
    assert table.groupby("kind")["detail"].nunique().to_dict() == {OWN_REAL: 3, OWN_CLONE: 3}
    assert "中位 100%" in attacks.by_device(table, Thresholds())


def test_badly_measured_responses_are_dropped():
    rng = np.random.default_rng(0)
    decay = rng.normal(0, 1, 22_050) * np.exp(-np.arange(22_050) / 800)
    good = np.concatenate([np.zeros(22_050), [20.0], decay])
    assert attacks._clean_response(good.astype(np.float32), 22_050).size == RATE // 2
    assert attacks._clean_response(rng.normal(0, 1, 44_100).astype(np.float32), 22_050) is None
