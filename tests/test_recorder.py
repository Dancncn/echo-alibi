"""不碰真实声卡，只检查声卡调用的方式和出错提示。"""

import threading

import numpy as np
import pytest

from echo_alibi import recorder
from echo_alibi.recorder import Device, Microphone, RecordError

MIC = Device(0, "麦克风 (测试)", 2, 16_000)


class FakeStream:
    threads: list = []
    failures: list = []

    def __init__(self, callback, channels, **_options):
        FakeStream.threads.append(threading.current_thread().name)
        if FakeStream.failures:
            raise FakeStream.failures.pop(0)
        self.callback, self.channels, self.running = callback, channels, False

    def start(self):
        self.running = True
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self):
        class Status:
            input_overflow = False

        while self.running:
            self.callback(np.full((160, self.channels), 0.1, np.float32), 160, None, Status())
            threading.Event().wait(0.001)

    def close(self):
        FakeStream.threads.append(threading.current_thread().name)
        self.running = False


@pytest.fixture(autouse=True)
def fake_card(monkeypatch):
    FakeStream.threads, FakeStream.failures = [], []
    monkeypatch.setattr(recorder.sd, "InputStream", FakeStream)
    monkeypatch.setattr(recorder, "_reason", str)


def test_sound_card_is_only_touched_from_its_own_thread():
    """回归：在没初始化 COM 的线程里打开 WASAPI 会失败，并一直占着麦克风。"""
    microphone, taken = Microphone(MIC), []
    for step in (microphone.__enter__, lambda: taken.append(microphone.take(0.1)), microphone.__exit__):
        worker = threading.Thread(target=step)
        worker.start()
        worker.join()
    assert taken[0].size == 1600
    assert len(FakeStream.threads) == 2 and all(name.startswith("sound-card") for name in FakeStream.threads)


def test_falls_back_to_shared_mode_and_says_so():
    FakeStream.failures = [recorder.sd.PortAudioError("x"), recorder.sd.PortAudioError("x")]
    with Microphone(MIC) as microphone:
        assert microphone.mode == "共享"
        assert "共享模式" in recorder.describe(microphone)


def test_first_failure_is_reported():
    FakeStream.failures = [recorder.sd.PortAudioError(text) for text in ("真正的原因", "后果", "后果", "后果")]
    with pytest.raises(RecordError, match="真正的原因"):
        Microphone(MIC).__enter__()
