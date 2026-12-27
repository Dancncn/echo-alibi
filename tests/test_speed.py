from conftest import FakeDetector, FakeEncoder
from echo_alibi import speed


def test_speed_measures_every_step_with_new_audio_each_time(monkeypatch):
    encoder, heard = FakeEncoder(), []
    detector = FakeDetector()
    detector.risk = lambda wave: heard.append(wave.sum()) or 0.0
    monkeypatch.setattr(speed, "SpeakerEncoder", lambda: encoder)
    monkeypatch.setattr(speed, "load_detectors", lambda: {speed.GATES[0]: detector, "对照": FakeDetector(error=AssertionError)})
    table, device = speed.run(rounds=3)
    assert len(table) == len(speed.LENGTHS_S) and (table["合计"] > 0).all() and device
    assert encoder.calls == len(heard) == 1 + len(speed.LENGTHS_S) * 4
    assert len(set(heard[2:5])) == 3  # 每次换新的声音，否则会用上次的缓存
