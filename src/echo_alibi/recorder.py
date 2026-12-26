"""直接从声卡录音，以及用扬声器播放再录回来。

不走浏览器：浏览器会不会加回声消除、降噪和自动增益，因浏览器和设备而异，Gradio 也没有提供关闭它们的选项，
录音条件就不可控。
麦克风优先用 WASAPI 独占模式，绕过 Nahimic、Windows 音频增强这类系统音效。
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import soxr

from .audio import BadAudio, _frame_db, prepare, set_level, to_16k, voiced_span
from .config import SAMPLE_RATE

WARMUP_S = 0.3
PLAYBACK_DBFS = -23.0
MIN_ENVELOPE_MATCH = 0.6


class RecordError(RuntimeError):
    """录音或播放失败，消息直接给用户看。"""


def _init_com() -> None:
    if sys.platform == "win32":
        ctypes.windll.ole32.CoInitializeEx(None, 0)


# WASAPI 要求打开设备的线程先初始化 COM。没初始化时打开会失败，还会一直占着麦克风不放，
# 直到进程退出。网页请求每次可能落在不同线程，所以声卡操作全部交给这一条线程。
_SOUND = ThreadPoolExecutor(1, thread_name_prefix="sound-card", initializer=_init_com)


def _reason(exc: Exception) -> str:
    """把 PortAudio 的底层错误换成能照着处理的话。"""
    info = sd._lib.Pa_GetLastHostErrorInfo()
    text = sd._ffi.string(info.errorText).decode("utf-8", "replace") if info else ""
    if "DEVICE_IN_USE" in text:
        return "它正被别的程序占用，请关掉那个程序，或换一个设备"
    if "ACCESSDENIED" in text.upper().replace("_", ""):
        return "Windows 没有允许访问，请在“设置 → 隐私和安全性 → 麦克风”里打开"
    return f"{exc}（{text}）" if text else str(exc)


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    channels: int
    rate: int


@dataclass(frozen=True)
class Capture:
    wave: np.ndarray
    rate: int
    condition: str


def devices(kind: str) -> list[Device]:
    """kind 为 input 或 output，系统默认设备排在最前。"""
    apis = sd.query_hostapis()
    api = next((index for index, item in enumerate(apis) if "WASAPI" in item["name"]), None)
    if api is None:
        return []
    default = apis[api][f"default_{kind}_device"]
    found = [
        Device(index, item["name"], item[f"max_{kind}_channels"], int(item["default_samplerate"]))
        for index, item in enumerate(sd.query_devices())
        if item["hostapi"] == api and item[f"max_{kind}_channels"] > 0
    ]
    return sorted(found, key=lambda item: item.index != default)


def refresh_devices() -> None:
    """插拔设备后重新扫描。PortAudio 只在初始化时读设备列表。"""
    _SOUND.submit(lambda: (sd._terminate(), sd._initialize())).result()


def find(kind: str, name: str | None) -> Device:
    available = devices(kind)
    label = "麦克风" if kind == "input" else "扬声器"
    if not available:
        raise RecordError(f"没有找到可用的{label}")
    if name is None:
        return available[0]
    for item in available:
        if item.name == name:
            return item
    raise RecordError(f"找不到{label}：{name}，请刷新设备列表")


class Microphone:
    """打开后先丢掉开头的杂音；take() 或 start() 之后的声音才算数。"""

    def __init__(self, device: Device) -> None:
        self.device = device
        self.mode = ""
        self.overflowed = False
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._count = 0
        self._ready = threading.Condition()

    def __enter__(self) -> "Microphone":
        return _SOUND.submit(self._open).result()

    def _open(self) -> "Microphone":
        problems = []
        for mode, exclusive in (("独占", True), ("共享", False)):
            for channels in dict.fromkeys((1, self.device.channels)):
                try:
                    self._stream = sd.InputStream(
                        device=self.device.index, samplerate=self.device.rate, channels=channels,
                        dtype="float32", callback=self._on_audio,
                        extra_settings=sd.WasapiSettings(exclusive=exclusive),
                    )
                    self._stream.start()
                    self._wait(WARMUP_S)
                except (sd.PortAudioError, RecordError) as exc:
                    problems.append(_reason(exc) if isinstance(exc, sd.PortAudioError) else str(exc))
                    self._close()
                    continue
                self.mode = mode
                return self
        raise RecordError(f"打不开麦克风“{self.device.name}”：{problems[0]}")

    def __exit__(self, *_exc) -> None:
        _SOUND.submit(self._close).result()

    def start(self) -> None:
        with self._ready:
            self._chunks, self._count, self.overflowed = [], 0, False

    def finish(self) -> np.ndarray:
        with self._ready:
            return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def take(self, seconds: float) -> np.ndarray:
        self.start()
        self._wait(seconds)
        return self.finish()[: int(seconds * self.device.rate)]

    def _wait(self, seconds: float) -> None:
        need = int(seconds * self.device.rate)
        with self._ready:
            if not self._ready.wait_for(lambda: self._count >= need, timeout=seconds + 2):
                raise RecordError("麦克风没有返回数据")

    def _on_audio(self, data: np.ndarray, count: int, _time, status) -> None:
        with self._ready:
            self.overflowed |= bool(status.input_overflow)
            self._chunks.append(data[:, 0].copy())
            self._count += count
            self._ready.notify_all()

    def _close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self.start()


def describe(microphone: Microphone, speaker: Device | None = None, note: str = "") -> str:
    parts = [f"麦克风={microphone.device.name}", f"{microphone.mode}模式", f"{microphone.device.rate}Hz"]
    if speaker:
        parts.insert(0, f"扬声器={speaker.name}")
        parts.append(f"播放响度={PLAYBACK_DBFS:g}dBFS")
    if note.strip():
        parts.append(note.strip())
    return "；".join(parts)


def record(seconds: float, device: Device, note: str = "", on_ready=None) -> Capture:
    """录固定时长。麦克风就绪、可以开口时调用 on_ready。"""
    with Microphone(device) as microphone:
        if on_ready:
            on_ready()
        wave = microphone.take(seconds)
        if microphone.overflowed:
            raise RecordError("录音时有数据丢失，请关掉占用较高的程序后重录")
        return Capture(wave, device.rate, describe(microphone, note=note))


def playback_wave(wave: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """只保留语音段并统一响度，保证 A 和 B 以同样的音量播放。"""
    start, end = voiced_span(to_16k(wave, rate))
    ratio = rate / SAMPLE_RATE
    speech = np.asarray(wave, dtype=np.float32)[int(start * ratio): int(end * ratio)]
    if rate != target_rate:
        speech = soxr.resample(speech, rate, target_rate, quality="VHQ")
    return set_level(speech, PLAYBACK_DBFS, peak_limit=0.9)


def replay(wave: np.ndarray, rate: int, speaker: Device, microphone: Device, note: str = "") -> Capture:
    """播放一条语音，同时用麦克风录回来，并确认录到的确实是它。"""
    speech = playback_wave(wave, rate, speaker.rate)
    padded = np.concatenate([np.zeros(int(0.5 * speaker.rate), np.float32), speech,
                             np.zeros(int(0.2 * speaker.rate), np.float32)])
    with Microphone(microphone) as source:
        source.start()
        _play(padded, speaker)
        time.sleep(0.4)
        recorded = source.finish()
        condition = describe(source, speaker, note)
        overflowed = source.overflowed
    if overflowed:
        raise RecordError("重录时有数据丢失")
    try:
        prepare(recorded, microphone.rate)
    except BadAudio as exc:
        raise RecordError(f"没有录到播放的声音（{exc}），请调高音箱音量或靠近麦克风") from exc
    match = envelope_match(to_16k(speech, speaker.rate), to_16k(recorded, microphone.rate))
    if match < MIN_ENVELOPE_MATCH:
        raise RecordError(f"录到的声音和播放内容对不上（相似度 {match:.2f}），可能有杂音干扰")
    return Capture(recorded, microphone.rate, condition)


def _play(wave: np.ndarray, speaker: Device) -> None:
    _SOUND.submit(_play_now, wave, speaker).result()


def _play_now(wave: np.ndarray, speaker: Device) -> None:
    channels = min(2, speaker.channels)
    try:
        with sd.OutputStream(device=speaker.index, samplerate=speaker.rate, channels=channels,
                             dtype="float32") as stream:
            stream.write(np.repeat(wave[:, None], channels, axis=1))
    except sd.PortAudioError as exc:
        raise RecordError(f"扬声器“{speaker.name}”播放失败：{_reason(exc)}") from exc


def envelope_match(played: np.ndarray, recorded: np.ndarray) -> float:
    """两段声音响度起伏的最大相关系数，1 表示完全一致。输入都是 16 kHz。"""
    short, long = (np.maximum(level, level.max() - 30) for level in (_frame_db(played), _frame_db(recorded)))
    if long.size < short.size:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(long, short.size)
    centred = windows - windows.mean(axis=1, keepdims=True)
    reference = short - short.mean()
    scale = np.linalg.norm(centred, axis=1) * np.linalg.norm(reference)
    return float(np.max(centred @ reference / np.maximum(scale, 1e-9)))
