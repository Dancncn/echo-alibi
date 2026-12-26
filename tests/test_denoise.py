import io
import multiprocessing
import pickle
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf

from conftest import RATE, make_speech
from echo_alibi import denoise
from echo_alibi.config import MODELS
from echo_alibi.denoise import DENOISERS, WEIGHTS, Denoiser, load
from echo_alibi.models import CABIN, missing

VOICES = MODELS / "public" / "ASVspoof2017_V2_dev.zip"
NEEDS = {"gtcrn": ["gtcrn.onnx"], "dpdfnet": ["dpdfnet.onnx"], "dtln": ["dtln_1.onnx", "dtln_2.onnx"]}


def ready(name: str) -> bool:
    if name == "webrtc":
        return bool(denoise.import_module("importlib.util").find_spec("pywebrtc_audio"))
    return not missing(CABIN) if name == "metricgan" else all((denoise.FOLDER / file).is_file() for file in NEEDS[name])


REAL = [pytest.param(name, marks=pytest.mark.skipif(name != "wiener" and not ready(name), reason=f"{name} 还没下载"))
        for name in DENOISERS]


@pytest.fixture
def registry(monkeypatch):
    """换掉注册表和缓存，不碰真实模型。"""
    monkeypatch.setattr(denoise, "_LOADED", {})
    return lambda run: monkeypatch.setitem(DENOISERS, "wiener", denoise.Info("", "", "", "", lambda: run))


def noisy(seed: int = 0) -> np.ndarray:
    speech = make_speech(silence=0.5, seed=seed)
    return speech + np.random.default_rng(seed).normal(0, 0.01, speech.size).astype(np.float32)


def lag(output: np.ndarray, reference: np.ndarray) -> int:
    size = 2 * reference.size
    cross = np.fft.irfft(np.fft.rfft(output, size) * np.fft.rfft(reference, size).conj())
    peak = int(np.argmax(cross))
    return peak if peak < reference.size else peak - size


def _in_child(name: str, wave: np.ndarray, queue) -> None:
    queue.put(load(name)(wave))


def test_registry_is_complete():
    assert set(DENOISERS) == {"wiener", "metricgan", "gtcrn", "dpdfnet", "dtln", "webrtc"}
    assert all(info.title and info.principle and info.source and info.license for info in DENOISERS.values())
    assert set(WEIGHTS) == {file for files in NEEDS.values() for file in files}
    assert all(url.startswith("https://") and len(digest) == 64 for url, digest in WEIGHTS.values())


def test_unknown_name_lists_the_choices():
    with pytest.raises(ValueError, match="没有名为“rnnoise”的降噪器.*gtcrn"):
        load("rnnoise")


@pytest.mark.parametrize("wave", [np.zeros(0), np.zeros((2, 100)), np.array([0.0, np.nan])])
def test_bad_input_is_rejected(registry, wave):
    registry(lambda wave: wave)
    with pytest.raises(ValueError, match="单声道"):
        load("wiener")(wave)


@pytest.mark.parametrize("size", [1, 100, 4001])
def test_output_is_cut_to_the_input_length(registry, size):
    registry(lambda wave: np.append(wave.astype(np.float64), np.ones(50)))
    wave = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    output = load("wiener")(wave)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, wave)


def test_loads_once_even_from_many_threads(registry):
    registry(lambda wave: wave)
    with ThreadPoolExecutor(4) as pool:
        assert len({id(item) for item in pool.map(load, ["wiener"] * 16)}) == 1


@pytest.mark.parametrize("delay", [0, 96, 640])
@pytest.mark.parametrize("size", [1, 999, 16_000])
def test_stream_removes_the_model_delay(size, delay):
    """用一个只会延迟的假模型：先攒 delay 个采样再原样放出。"""
    wave = np.random.default_rng(0).normal(0, 0.1, size)

    def step(frame, states):
        states[0] = np.append(states[0], frame[:32])
        return np.append(states[0][-32 - delay:][:32], np.zeros(32))

    np.testing.assert_allclose(denoise._stream(wave, 64, 32, step, [np.zeros(delay)], delay), wave)


@pytest.mark.parametrize("content, message", [(b"broken", "不完整"), (None, "下载失败")])
def test_failed_download_leaves_no_weights(monkeypatch, tmp_path, content, message):
    class Reply:
        def read(self):
            if content is None:
                raise OSError("断网")
            return content

    monkeypatch.setattr(denoise, "FOLDER", tmp_path)
    monkeypatch.setattr(denoise.urllib.request, "urlopen", lambda url, timeout: Reply())
    with pytest.raises(RuntimeError, match=message):
        denoise.weight("gtcrn.onnx")
    assert not (tmp_path / "gtcrn.onnx").exists()


@pytest.mark.parametrize("name", REAL)
@pytest.mark.parametrize("size", [1, 500, 12_345])
def test_real_denoisers_keep_the_length(name, size):
    output = load(name)(noisy()[:size])
    assert output.shape == (size,) and output.dtype == np.float32 and np.isfinite(output).all()


@pytest.mark.parametrize("name", REAL)
@pytest.mark.skipif(not VOICES.is_file(), reason="公开语音还没下载")
def test_real_denoisers_do_not_shift_a_real_voice(name):
    """要用真人声音：DPDFNet 会把合成的谐波当成噪声几乎全部压掉。"""
    with zipfile.ZipFile(VOICES) as archive:
        wave, _ = sf.read(io.BytesIO(archive.read("ASVspoof2017_V2_dev/D_1000001.wav")), dtype="float32")
    assert lag(load(name)(wave), wave) == 0


@pytest.mark.parametrize("name", REAL)
def test_real_denoisers_lower_noise(name):
    wave = noisy()
    output, quiet = load(name)(wave), slice(RATE // 4, RATE // 2 - 800)
    assert np.std(output[quiet]) < 0.5 * np.std(wave[quiet])


@pytest.mark.parametrize("name", REAL)
def test_threads_do_not_disturb_each_other(name):
    model, waves = load(name), [noisy(seed) for seed in range(4)]
    alone = [model(wave) for wave in waves]
    with ThreadPoolExecutor(4) as pool:
        for one, many in zip(alone, pool.map(model, waves)):
            np.testing.assert_allclose(many, one, atol=1e-5)


@pytest.mark.parametrize("name", REAL)
def test_pickle_carries_only_the_name(name):
    data = pickle.dumps(load(name))
    assert len(data) < 200 and isinstance(pickle.loads(data), Denoiser)


@pytest.mark.skipif(not ready("gtcrn"), reason="gtcrn 还没下载")
def test_spawned_process_loads_its_own_copy():
    context = multiprocessing.get_context("spawn")
    queue, wave = context.Queue(), noisy()
    child = context.Process(target=_in_child, args=("gtcrn", wave, queue))
    child.start()
    output = queue.get(timeout=120)
    child.join(30)
    np.testing.assert_allclose(output, load("gtcrn")(wave), atol=1e-5)
