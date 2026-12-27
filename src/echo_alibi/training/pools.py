"""把各来源的语音切掉静音、统一响度，每个来源拼成一个大文件，训练时按位置直接读取。"""

from __future__ import annotations

import io
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from ..audio import BadAudio, prepare
from ..config import MODELS, SAMPLE_RATE
from .threads import single_threaded

TRAIN = MODELS / "train"
ECHOFAKE = MODELS / "public" / "echofake"
_ECHOFAKE = ("EchoFake/EchoFake", "4d8bd5f8458b55770d9cac6b944c7bd016168d3a")
POOL = TRAIN / "pool"
NOISE = POOL / "noise.npz"
MAX_S = 4.5
SOURCES = ("echofake", "car_speech", "far_live", "far_played", "phone_live", "aishell3", "clones", "decro", "mlaad", "asvspoof2017", "replaydf")
VAL_SHARE = 20  # 每 20 位说话人（或设备、合成工具）留一位只用来验证


def fetch_echofake(log=print) -> None:
    """EchoFake（MIT 许可），约 3 GB。已有的跳过。"""
    from huggingface_hub import HfApi, hf_hub_download

    ECHOFAKE.mkdir(parents=True, exist_ok=True)
    for name in HfApi().list_repo_files(_ECHOFAKE[0], repo_type="dataset", revision=_ECHOFAKE[1]):
        target = ECHOFAKE / Path(name).name
        if name.endswith(".parquet") and not target.is_file():
            log(f"下载  {_ECHOFAKE[0]}/{name}")
            part = hf_hub_download(_ECHOFAKE[0], name, repo_type="dataset", revision=_ECHOFAKE[1],
                                   local_dir=MODELS / "_download" / "echofake")
            Path(part).replace(target)


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """只取第一个声道，并且单独存一份，否则其余声道会一直占着内存。"""
    wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return np.ascontiguousarray(wave[:, 0]), rate


def _pack_noise() -> None:
    """噪声单独打包。让每个数据进程都去读 parquet，会各多占 1 到 2 GB 内存。"""
    table, clips = pd.read_parquet(TRAIN / "car_noise.parquet"), []
    for data in table["data"]:
        wave = decode(data)[0]
        clips.append((wave / (np.abs(wave).max() + 1e-9) * 32000).astype(np.int16))
    np.savez(NOISE, audio=np.concatenate(clips), sizes=[clip.size for clip in clips], split=table["split"].to_numpy(str))


def noise_clips(split: str) -> list[np.ndarray]:
    """车内噪声片段。响度没有意义，使用时会按信噪比重新调整。"""
    data = np.load(NOISE)
    clips = np.split(data["audio"], np.cumsum(data["sizes"])[:-1])
    return [clip.astype(np.float32) / 32767 for clip, part in zip(clips, data["split"]) if part == split]

def echofake(split: str) -> Iterator[dict]:
    """EchoFake 的一部分，整理成统一的列。open_set_eval 的音箱、麦克风、房间和合成工具都没参与训练，只用于测试。"""
    for file in sorted(ECHOFAKE.glob(f"{split}-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                replay, synthesis = row["replay_details"] or {}, row["synthesis_details"] or {}
                yield {"item_id": row["utt_id"], "source": "EchoFake", "speaker": row["source_speaker_id"] or "",
                       "device": f"{replay.get('player')} → {replay.get('recorder')}" if replay.get("player") else "",
                       "system": synthesis.get("model") or "", "synthetic": int(row["label"].endswith("fake")),
                       "played": int(row["label"].startswith("replay")), "lang": "en",
                       "split": "val" if split == "dev" else "train", "data": row["path"]["bytes"]}


def echofake_speakers() -> set[str]:
    """训练和验证部分出现过的说话人。"""
    files = [file for split in ("train", "dev") for file in ECHOFAKE.glob(f"{split}-*.parquet")]
    return set(pd.concat([pd.read_parquet(file, columns=["source_speaker_id"]) for file in files])["source_speaker_id"].dropna())


def _rows(name: str) -> Iterator[dict]:
    if name == "echofake":
        yield from echofake("train")
        yield from echofake("dev")
        return
    path = TRAIN / f"{name}.parquet"
    people = pd.read_parquet(path, columns=["speaker", "split"])
    # 车里的真人太少，按编号抽签可能一个都抽不到，所以直接留两位
    held = sorted(people.loc[people["split"] == "train", "speaker"].unique())[-2:] if name == "car_speech" else []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            if row["split"] == "test":
                continue
            key = row["system"] if name == "mlaad" else row["device"] if name == "replaydf" else row["speaker"]
            if row["speaker"] in held or (not held and zlib.crc32((key or row["item_id"]).encode()) % VAL_SHARE == 0):
                row["split"] = "val"
            yield row


def _clean(row: dict) -> tuple[dict, bytes] | None:
    try:
        wave = prepare(*decode(row.pop("data"))).wave
    except (BadAudio, sf.LibsndfileError):
        return None
    size = int(MAX_S * SAMPLE_RATE)
    start = zlib.crc32(row["item_id"].encode()) % (wave.size - size) if wave.size > size else 0
    return row, (np.clip(wave[start: start + size], -1, 1) * 32767).astype(np.int16).tobytes()


def build(names: tuple[str, ...] = SOURCES, workers: int = 6, log=print) -> None:
    """已经整理过的来源直接跳过。"""
    POOL.mkdir(parents=True, exist_ok=True)
    if not NOISE.is_file():
        _pack_noise()
    for name in names:
        index, audio = POOL / f"{name}.parquet", POOL / f"{name}.i16"
        if index.is_file():
            continue
        if name != "echofake" and not (TRAIN / f"{name}.parquet").is_file():
            raise FileNotFoundError(f"缺少训练数据 {name}.parquet，请先准备数据")
        rows, position, total, source = [], 0, 0, _rows(name)
        with single_threaded(), ProcessPoolExecutor(workers) as pool, audio.open("wb") as out:
            while group := list(islice(source, 2048)):
                total += len(group)
                for row, data in filter(None, pool.map(_clean, group, chunksize=32)):
                    out.write(data)
                    rows.append(row | {"file": name, "start": position, "size": len(data) // 2})
                    position += len(data) // 2
        pd.DataFrame(rows).to_parquet(index)
        log(f"{name}：{len(rows)} 条，{position / SAMPLE_RATE / 3600:.1f} 小时；"
            f"{total - len(rows)} 条没有清楚的人声，已去掉")


class Pool:
    """按位置读取整理好的语音。可以在多个进程里各开一份，不重复占内存。"""

    def __init__(self, folder: Path = POOL) -> None:
        self.index = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))], ignore_index=True)
        self._audio = {name: np.memmap(folder / f"{name}.i16", dtype=np.int16, mode="r")
                       for name in self.index["file"].unique()}
        self._place = list(zip(self.index["file"], self.index["start"], self.index["size"]))

    def wave(self, row: int) -> np.ndarray:
        file, start, size = self._place[row]
        return self._audio[file][start: start + size].astype(np.float32) / 32767