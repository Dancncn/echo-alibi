import hashlib
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from conftest import RATE, make_speech
from echo_alibi.audio import TARGET_DBFS, rms_dbfs
from echo_alibi.training import augment, download, feed, pools, trial
from echo_alibi.training.augment import CODECS, Scene, codec
from echo_alibi.training.threads import single_threaded


def click(delay: int, size: int = 800) -> np.ndarray:
    response = np.zeros(size, np.float32)
    response[delay] = 1.0
    return response


@pytest.fixture
def scene():
    noise = np.random.default_rng(0).normal(0, 0.05, 5 * RATE).astype(np.float32)
    return Scene(*(np.stack([click(delay)] * 2) for delay in (0, 5, 9)), [noise], [lambda wave: wave])


@pytest.mark.parametrize("play", [False, True])
def test_scene_keeps_length_and_level_and_is_repeatable(scene, play):
    speech = make_speech(silence=0)
    for seed in range(12):
        wave = scene(speech, np.random.default_rng(seed), play)
        assert wave.size == speech.size and wave.dtype == np.float32 and np.isfinite(wave).all()
        assert rms_dbfs(wave) == pytest.approx(TARGET_DBFS, abs=0.5)
        assert np.array_equal(wave, scene(speech, np.random.default_rng(seed), play))


def test_only_played_speech_goes_through_a_loudspeaker(scene, monkeypatch):
    used = []
    monkeypatch.setattr(augment, "distort", lambda wave, rng: used.append(1) or wave)
    for seed in range(10):
        scene(make_speech(silence=0), np.random.default_rng(seed), play=False)
    assert not used
    scene(make_speech(silence=0), np.random.default_rng(0), play=True)
    assert used


def test_far_recordings_get_no_extra_reflections(scene, monkeypatch):
    monkeypatch.setattr(Scene, "_cabin", lambda *_: pytest.fail("远场录音不应再叠加车内反射"))
    scene(make_speech(silence=0), np.random.default_rng(0), play=False, far=True)


def test_auto_gain_lifts_quiet_parts_only():
    loud, quiet = np.full(RATE, 0.1), np.full(RATE, 0.01)
    lifted = augment.auto_gain(np.concatenate([loud, quiet]) * np.sin(np.arange(2 * RATE)), np.random.default_rng(0))
    level = lambda part: rms_dbfs(part[RATE // 4: -RATE // 4])  # noqa: E731
    before = level(quiet * np.sin(np.arange(RATE)))
    assert level(lifted[:RATE]) == pytest.approx(level(loud * np.sin(np.arange(RATE))), abs=0.5)
    assert level(lifted[RATE:]) > before + 3


@pytest.mark.parametrize("name", CODECS)
def test_codec_keeps_speech_aligned(name):
    speech = make_speech(silence=0.2)
    decoded = codec(speech, name, 48_000)
    assert decoded.size == speech.size
    assert np.corrcoef(speech, decoded)[0, 1] > 0.95


def test_scores_come_back_in_the_original_order():
    clips = [np.full(size, index, np.float32) for index, size in enumerate((40_000, 8_000, 90_000, 24_000, 24_050))]
    sizes = []

    def run(batch):
        sizes.append(batch.shape[1])
        return batch[:, :1]

    assert trial.by_length(clips, run)[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert min(sizes) == RATE and max(sizes) == 4 * RATE  # 太短的循环补到 1 秒，太长的只取前 4 秒


def test_summary_counts_a_hit_when_either_risk_is_high():
    table = pd.DataFrame({"case": "甲", "condition": "文件", "synthetic": [0, 0, 1, 1], "played": [0, 1, 0, 1],
                          "rejected": ["", "", "", "没有人声"], "synthetic_risk": [0.0, 0.0, 2.0, 9.0],
                          "played_risk": [0.0, 3.0, 0.0, 9.0]})
    row = trial.summarise(table, {"synthetic_risk": 1.0, "played_risk": 1.0}).iloc[0]
    assert row["真人开口，误拦"] == "0%（0/1）" and row["合成直接送入，拦下"] == "100%（1/1）"
    assert row["真人录音经音箱，拦下"] == "100%（1/1）" and row["合成经音箱，拦下"] == ""  # 被拒收的不计数


def test_headline_separates_confirmation_from_blocking():
    risks = [(0.0, 0.0, 0.0), (2.0, 1.5, 0.0), (0.0, 0.0, 9.0)]  # 改造前、合成、回放
    table = pd.DataFrame([{"case": "本人", "condition": "文件", "synthetic": 1, "played": 0, "rejected": "",
                           "spectra-aasist": before, "robust": fake, "replay": play} for before, fake, play in risks])
    row = trial.headline(table, {"robust": 1.0, "replay": 1.0}, {"robust": 5.0, "replay": 5.0}).iloc[0]
    assert row.tolist() == ["本人的克隆，直接送入", "33%（1/3）", "67%（2/3）", "33%（1/3）"]
    known = {item.title for group in (trial.DIRECT, trial.PLAYED, trial.SPOKEN_IN_CAR, trial.PLAYED_IN_CAR, trial.IN_CAR)
             for item in group}
    assert {name for *_, names in trial.SCENES for name in names} <= known
    assert {name for item in trial.CONTRASTS for name in item.attack + item.normal} <= known


def test_contrast_uses_whichever_risk_is_higher_and_skips_missing_groups():
    row = {"case": "CFAD", "condition": "文件", "played": 0, "rejected": "", "spectra-aasist": 0.0}
    table = pd.DataFrame([row | {"synthetic": synthetic, "robust": fake, "replay": play} for synthetic, fake, play in
                          ((0, 0.0, 0.0), (0, 0.1, 0.0), (1, 5.0, 0.0), (1, 0.0, 5.0))])
    apart = trial.contrast(table, {"robust": 1.0, "replay": 1.0})
    assert apart["对照"].tolist() == ["合成语音直接送入（CFAD）"]
    found = apart.iloc[0]
    assert (found["真人"], found["攻击"], found["改造后等错误率"], found["改造后AUC"]) == (2, 2, 0, 1)
    assert found["改造前AUC"] == 0.5


def test_groups_balance_synthesis_tools_and_devices():
    rows = pd.DataFrame({"system": ["a"] * 9 + ["b", ""], "device": [""] * 10 + ["音箱"]})
    assert sorted(len(group) for group in feed._groups(rows)) == [1, 1, 9]


def test_pool_reads_each_clip_back(tmp_path):
    clips = [np.arange(5, dtype=np.int16), np.arange(100, 103, dtype=np.int16)]
    (tmp_path / "x.i16").write_bytes(b"".join(clip.tobytes() for clip in clips))
    pd.DataFrame({"file": "x", "start": [0, 5], "size": [5, 3]}).to_parquet(tmp_path / "x.parquet")
    pool = pools.Pool(tmp_path)
    assert all(np.allclose(pool.wave(row) * 32767, clip) for row, clip in enumerate(clips))


def test_feed_reports_a_failed_worker_instead_of_hanging():
    recipe = feed.Recipe(split="没有这个切分")
    with pytest.raises(Exception):
        next(feed.batches(recipe, range(99), workers=1, ahead=1))


def test_thread_limit_only_applies_inside(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with single_threaded():
        assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "7" and "MKL_NUM_THREADS" not in os.environ


def test_head_gives_two_scores_for_any_length():
    torch = pytest.importorskip("torch")
    from echo_alibi.training.network import WIDTH, Head, risk

    head = Head().eval()
    for frames in (49, 199):
        assert head(torch.randn(3, frames, WIDTH)).shape == (3, 2)
    assert risk(torch.tensor([[2.0, 0.5]])).item() == 1.5


@pytest.fixture
def unreliable(monkeypatch):
    """本机临时网站，每次最多给 4 字节。broken 为真时，第 8 字节以后的请求都会中途断开。"""
    body, state = bytes(range(20)), {"broken": True, "starts": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            first, last = (int(value) for value in self.headers["Range"].removeprefix("bytes=").split("-"))
            part = body[first:last + 1]
            state["starts"].append(first)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{first + len(part) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part[:1] if state["broken"] and first >= 8 else part)

        def log_message(self, *_args):
            pass

    monkeypatch.setattr(download, "CHUNK", 4)
    monkeypatch.setattr(download, "WORKERS", 1)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/data.zip", body, state
    server.shutdown()
    server.server_close()


def test_broken_download_leaves_no_finished_file_and_resumes(unreliable, tmp_path):
    url, body, state = unreliable
    path, md5 = tmp_path / "data.zip", hashlib.md5(body).hexdigest()
    with pytest.raises(RuntimeError, match="代理"):
        download.fetch(path, url, len(body), md5, log=lambda _: None)
    assert [file.name for file in tmp_path.iterdir()] == ["data.zip.part"]
    state.update(broken=False, starts=[])
    download.fetch(path, url, len(body), md5, log=lambda _: None)
    assert path.read_bytes() == body and [file.name for file in tmp_path.iterdir()] == ["data.zip"]
    assert state["starts"] == [0, 8, 12, 16]  # 先问大小，再从断开的地方接着下


def test_wrong_size_or_content_is_reported(unreliable, tmp_path):
    url, body, state = unreliable
    state["broken"] = False
    with pytest.raises(RuntimeError, match="大小不对"):
        download.fetch(tmp_path / "data.zip", url, len(body) + 1, "", log=lambda _: None)
    with pytest.raises(RuntimeError, match="内容不对"):
        download.fetch(tmp_path / "data.zip", url, len(body), "0" * 32, log=lambda _: None)
    assert not list(tmp_path.iterdir())
