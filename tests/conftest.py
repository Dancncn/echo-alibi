import numpy as np
import pytest

from echo_alibi.store import Store

RATE = 16_000


def make_speech(seconds: float = 1.2, silence: float = 0.5, level: float = 0.1, seed: int = 0) -> np.ndarray:
    """音节状起伏的带噪谐波，前后带静音。只用来测试信号处理，不是真人声音。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = 140 + 40 * rng.random()
    tone = sum(np.sin(2 * np.pi * pitch * k * t + rng.random()) / k for k in range(1, 12))
    beats = np.interp(t, np.linspace(0, seconds, 12), 0.25 + 0.75 * rng.random(12))
    speech = level * tone * beats + rng.normal(0, level * 0.02, t.size)
    pad = rng.normal(0, 1e-4, int(silence * RATE))
    return np.concatenate([pad, speech, pad]).astype(np.float32)


class FakeEncoder:
    """按音量之外的特征返回固定向量：seed 相同的人向量相同。"""

    def __init__(self, vector=(1.0, 0.0)):
        self.vector = np.array(vector, dtype=np.float32)
        self.calls = 0

    def embed(self, wave):
        self.calls += 1
        return self.vector / np.linalg.norm(self.vector)


class FakeDetector:
    def __init__(self, value=0.0, error=None):
        self.value, self.error = value, error

    def risk(self, wave):
        if self.error:
            raise self.error
        return self.value


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")
