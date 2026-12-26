"""真实车内的真人语音和车内噪声，取自 AISHELL-5 的 Dev、Eval1、Eval2。
来源 https://www.openslr.org/159/ ，许可 CC BY-SA 4.0：使用要署名，改编后再发布要用同样的许可。
car_speech  单人说话、前后都安静的句子，远场车门麦克风和近场头戴麦克风各一份
car_noise   Dev 里没有人说话的远场片段，4 个车门麦克风都保留。标注漏了不少说话声，所以还用 Silero VAD 查一遍
"""

from __future__ import annotations

import io
import re
import tarfile
from itertools import groupby
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt

from ..config import MODELS, SAMPLE_RATE
from .download import fetch

SPEECH, NOISE = MODELS / "train" / "car_speech.parquet", MODELS / "train" / "car_noise.parquet"
ARCHIVES, VAD = MODELS / "_download" / "aishell5", MODELS / "_download" / "silero-vad" / "silero_vad.onnx"
PARTS = {"Dev": (1916430826, "1a32d30bf0dad32b2cba7a19737fbe2c"), "Eval1": (1727013906, "61102b73009cf642dd39843166af6899"),
         "Eval2": (1885457834, "0e13f08269a730c3ac143d9ede728f2a")}  # 大小和 MD5。官方没有公布 MD5，取自完整解过一遍的文件
DEV_TEST = {"P0247", "P0248"}  # Dev 只有固定搭档的 3 对人，留一对测试；Eval1 全部训练，Eval2 全部测试
VAD_SOURCE = ("https://github.com/snakers4/silero-vad/raw/v6.2/src/silero_vad/data/silero_vad.onnx",
              2327524, "302cb198a7bb0400c62b73db2942737f")
DOORS = ("DX01C01", "DX02C01", "DX03C01", "DX04C01")  # 个别场次还有 DX05、DX06，官方没有说明，不用
PAD_S = 0.3  # 句子前后留一点底噪，用来估信噪比；这段时间里也不能有人说话
MIN_S, MAX_S, PER_SPEAKER = 1.0, 6.0, 60  # MAX_S 含前后留白
NOISE_MIN_S, NOISE_MAX_S, _FRAME = 4.0, 15.0, 512  # VAD 每次看 512 个采样，32 毫秒
_VOICE = butter(4, [300, 3400], btype="bandpass", fs=SAMPLE_RATE, output="sos")
_TIER = re.compile(r'name = "(.*?)"(.*?)(?=item \[\d+\]:|\Z)', re.S)
_INTERVAL = re.compile(r'xmin = (\S+)\s+xmax = (\S+)\s+text = "((?:[^"]|"")*)"')


def _members(part: str, suffix: str):
    """顺序读压缩包，逐个给出 (场次, 文件名, 内容)。"""
    with tarfile.open(ARCHIVES / f"{part}.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name.endswith(suffix):
                yield Path(member.name).parent.name, Path(member.name).stem, archive.extractfile(member).read()


def _labels(part: str) -> tuple[dict, dict]:
    """返回 {场次: 所有人的说话区间} 和 {场次: {说话人: 近场文件名}}。"""
    talk, near = {}, {}
    for session, stem, data in _members(part, ".TextGrid"):
        for speaker, body in _TIER.findall(data.decode("utf-8")):
            spans = {(speaker, float(a), float(b), text) for a, b, text in _INTERVAL.findall(body) if text.strip()}
            talk.setdefault(session, set()).update(spans)
            if stem.startswith("DA"):
                near.setdefault(session, {})[speaker] = stem
    return talk, near


def _sentences(talk: set) -> list[tuple[str, float, float]]:
    """前后留白内没有任何人说话、标注里没有听不清的字（*）、长度合适的句子。"""
    return [(speaker, a, b) for speaker, a, b, text in sorted(talk)
            if "*" not in text and a >= PAD_S and b - a >= MIN_S and b - a + 2 * PAD_S <= MAX_S
            and all((who, x, y) == (speaker, a, b) or y <= a - PAD_S or x >= b + PAD_S for who, x, y, _ in talk)]


def _voiced(vad, wave: np.ndarray) -> np.ndarray:
    """逐帧判断有没有人声。先调到统一响度，远场的人声才检得出。"""
    wave = wave / max(float(np.sqrt(np.mean(np.square(wave, dtype=np.float64)))), 1.0) * 0.05
    wave = np.pad(wave.astype(np.float32), (64, 0))  # 模型要求每帧带上前面 64 个采样
    state, rate, found = np.zeros((2, 1, 128), np.float32), np.array(SAMPLE_RATE), []
    for start in range(0, len(wave) - 64 - _FRAME + 1, _FRAME):
        risk, state = vad.run(None, {"input": wave[None, start:start + 64 + _FRAME], "state": state, "sr": rate})
        found.append(risk[0, 0] > 0.5)
    return np.array(found)


def _gaps(busy: np.ndarray) -> list[tuple[int, int]]:
    """连续空闲不少于 4 秒的帧区间。"""
    edges = np.flatnonzero(np.diff(np.concatenate([[True], busy, [True]]))).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if (b - a) * _FRAME >= NOISE_MIN_S * SAMPLE_RATE]


def _quiet(vad, talk: set, dead: np.ndarray, waves: list[np.ndarray]):
    """没有任何人说话的采样区间，离说话至少 PAD_S，切成 4 到 15 秒。"""
    busy, pad = dead.copy(), int(np.ceil(PAD_S * SAMPLE_RATE / _FRAME))
    for _, a, b, _ in talk:
        busy[max(0, int((a - PAD_S) * SAMPLE_RATE / _FRAME)):int((b + PAD_S) * SAMPLE_RATE / _FRAME) + 1] = True
    for a, b in _gaps(busy):
        for wave in waves:
            for hit in np.flatnonzero(_voiced(vad, wave[a * _FRAME:b * _FRAME])):
                busy[max(0, a + hit - pad):a + hit + pad + 1] = True
    for a, b in _gaps(busy):
        for start in range(a, b, int(NOISE_MAX_S * SAMPLE_RATE / _FRAME)):
            end = min(b, start + int(NOISE_MAX_S * SAMPLE_RATE / _FRAME))
            heard = any(_voiced(vad, wave[start * _FRAME:end * _FRAME]).any() for wave in waves)  # 单独再查，轻声才不会漏
            if (end - start) * _FRAME >= NOISE_MIN_S * SAMPLE_RATE and not heard:
                yield start * _FRAME, end * _FRAME


def _flac(wave: np.ndarray) -> bytes:
    sf.write(buffer := io.BytesIO(), wave, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def _read(part: str, vad, rng) -> tuple[list[dict], list[tuple]]:
    """处理一个压缩包，返回语音和噪声。"""
    talk, near = _labels(part)
    pools, noise, prefix = {}, [], "" if part == "Dev" else f"{part}-"
    for session, files in groupby(_members(part, ".wav"), key=lambda entry: entry[0]):
        split = "test" if part == "Eval2" or DEV_TEST & near[session].keys() else "train"
        waves = {stem: sf.read(io.BytesIO(data), dtype="int16")[0] for _, stem, data in files}
        doors = np.stack([waves[door] for door in DOORS], axis=1)
        dead = ~doors[:len(doors) // _FRAME * _FRAME].reshape(-1, _FRAME * len(DOORS)).any(axis=1)  # 有时会同时断开，录成全零
        for speaker, a, b in _sentences(talk[session]):
            said = slice(int(a * SAMPLE_RATE), int(b * SAMPLE_RATE))
            padded = slice(int((a - PAD_S) * SAMPLE_RATE), int((b + PAD_S) * SAMPLE_RATE))
            if not dead[padded.start // _FRAME:padded.stop // _FRAME + 1].any():
                loudest = np.square(sosfilt(_VOICE, doors[said], axis=0)).mean(axis=0).argmax()
                far, close = doors[:, loudest], waves[near[session][speaker]]
                pools.setdefault(speaker, []).append((_voiced(vad, close[said]).sum() * _FRAME >= 0.3 * SAMPLE_RATE, [
                    {"item_id": f"{prefix}{session}_{speaker}_{round(a * 1000):07d}_{device}", "source": "AISHELL-5",
                     "speaker": speaker, "device": device, "system": "", "synthetic": 0, "played": 0, "lang": "zh",
                     "split": split, "data": _flac(wave[padded])} for device, wave in (("far", far), ("near", close))]))
        for a, b in _quiet(vad, talk[session], dead, [waves[s] for s in (*DOORS, *near[session].values())]) if part == "Dev" else ():
            noise.append((f"{session}_{a * 1000 // SAMPLE_RATE:07d}", session, split, _flac(doors[a:b])))
    kept = [[pool[index][1] for index in rng.permutation(len(pool)) if pool[index][0]][:PER_SPEAKER]
            for _, pool in sorted(pools.items())]  # 近场也检不出人声的不要
    return [row for pairs in kept for pair in pairs for row in pair], noise


def build(log=print) -> None:
    """生成两个 parquet，已有的直接复用。首次下载约 5.5 GB。"""
    if SPEECH.is_file() and NOISE.is_file():
        return log("车内语音和噪声已经准备好了")
    fetch(VAD, *VAD_SOURCE, log)
    for part, expected in PARTS.items():
        fetch(ARCHIVES / f"{part}.tar.gz", f"https://openslr.trmal.net/resources/159/{part}.tar.gz", *expected, log)
    (options := onnxruntime.SessionOptions()).intra_op_num_threads = 1
    vad, rng = onnxruntime.InferenceSession(str(VAD), options, providers=["CPUExecutionProvider"]), np.random.default_rng(0)
    SPEECH.parent.mkdir(parents=True, exist_ok=True)
    results = [_read(part, vad, rng) for part in PARTS]
    table = pd.DataFrame([row for speech, _ in results for row in speech]).astype({"synthetic": "int8", "played": "int8"})
    if table.groupby("speaker")["split"].nunique().max() > 1:
        raise RuntimeError("有说话人同时出现在训练和测试里，请检查切分")
    table.sort_values("item_id").to_parquet(SPEECH, index=False)
    log(f"语音 {len(table)} 行")
    if not NOISE.is_file():  # 已有的可能加过别的行车噪声，不覆盖
        noise = pd.DataFrame([row for _, noise in results for row in noise], columns=["item_id", "session", "split", "data"])
        noise.sort_values("item_id").to_parquet(NOISE, index=False)
