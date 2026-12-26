"""真实车内的声学响应和行车噪声，用来仿真“车里有人开口”和“车载音响在播放”。

CAVEMOVE            4 款车，CC BY 4.0，https://zenodo.org/records/17404917
In-Car McVAMPIRE    奔驰 V 级，CC BY 4.0，https://zenodo.org/records/12806684

mouth   人嘴位置的声源。McVAMPIRE 用 GRAS 44AA 人工嘴，频响已补偿；CAVEMOVE 用 NTi TalkBox，
        是模仿人声的小音箱，说明里没提补偿，响应里带着这只音箱自己的音色
stereo  车载音响。CAVEMOVE 录的就是所有音箱一起响；McVAMPIRE 逐只测量，另外相加出 seat="all"
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from ..config import MODELS, SAMPLE_RATE
from .car_speech import NOISE, _flac
from .download import fetch, fetch_members

RESPONSES = MODELS / "train" / "car_responses.npz"
CAVEMOVE = MODELS / "_download" / "cavemove" / "cavemove_dataset"
CAVEMOVE_URL, CAVEMOVE_FILES = "https://zenodo.org/api/records/17404917/files/cavemove_dataset.zip/content", 268
MCVAMPIRE = MODELS / "_download" / "mcvampire" / "In-Car_McVAMPIRE_V1.0.zip"
MCVAMPIRE_SOURCE = ("https://zenodo.org/api/records/12806684/files/In-Car_McVAMPIRE_V1.0.zip/content",
                    256172199, "187b2d91cb8a3b0ea0ae397a3de8afe0")
SPEEDS = (0, 50, 70, 90, 110)  # CAVEMOVE 只取这几档车速的噪声
_STATE = re.compile(r"cavemove_dataset/([\w-]+)/(\w+)/noise/s(\d+)_(w\d)(?:_ver1)?\.wav")
VAN = "Mercedes_V-class"
TEST_CARS = {VAN, "Smart_forfour"}
PER_CAR = 200
LEAD, LONGEST = int(0.002 * SAMPLE_RATE), int(0.3 * SAMPLE_RATE)
NOISE_S = 15
VAN_MICS = [0, 2, 4, 6, 8, 10, 12, 13]  # FLAC 最多 8 声道，成对的麦克风只留一支
FIELDS = ["car", "kind", "mic", "seat", "window"]


def _used(names: list[str]) -> list[str]:
    """CAVEMOVE 里用得到的文件：全部响应，加上每个“车型、车速、车窗”状态一段噪声，两种麦克风摆法轮流取。"""
    states: dict[tuple, list[str]] = {}
    for name in sorted(names):
        if (found := _STATE.fullmatch(name)) and int(found[3]) in SPEEDS:
            states.setdefault((found[1], int(found[3]), found[4]), []).append(name)
    noise = [options[turn % len(options)] for turn, (_, options) in enumerate(sorted(states.items()))]
    return [name for name in names if re.search(r"IRs/[^/]+\.wav$", name)] + noise


def _split(car: str) -> str:
    return "test" if car in TEST_CARS else "train"


def _trim(wave: np.ndarray, rate: int) -> np.ndarray:
    """转 16 kHz，从直达声前 2 毫秒开始，峰值归一。直达声取首个达到峰值十分之一的位置。"""
    wave = np.concatenate([np.zeros(LEAD), soxr.resample(wave, rate, SAMPLE_RATE, quality="VHQ")])
    level = np.abs(wave)
    start = int((level > 0.1 * level.max()).argmax()) - LEAD
    return (wave[start:start + LONGEST] / level.max()).astype(np.float32)


def _cavemove() -> list[tuple]:
    rows = []
    for path in sorted(CAVEMOVE.glob("*/*/*IRs/*.wav")):
        car, setup, folder = path.parts[-4:-1]
        seat, _, window = path.stem.rpartition("_")
        kind = "stereo" if folder == "radio_IRs" else "mouth"
        waves, rate = sf.read(path, always_2d=True)
        rows += [(car, kind, f"{setup}-{mic + 1}", seat or "all", window, _trim(wave, rate))
                 for mic, wave in enumerate(waves.T)]
    return rows


def _mcvampire() -> list[tuple]:
    rows, stereo = [], []
    with zipfile.ZipFile(MCVAMPIRE) as archive:
        for name in sorted(name for name in archive.namelist() if name.startswith("ir/ir_")):
            waves, rate = sf.read(io.BytesIO(archive.read(name)), always_2d=True)
            kind, seat = ("mouth", name[12:-4]) if "mouth" in name else ("stereo", name[6:-4])
            if kind == "stereo":
                stereo.append(waves)
            rows += [(VAN, kind, f"overhead-{mic + 1}", seat, "", _trim(wave, rate)) for mic, wave in enumerate(waves.T)]
    together = np.sum(stereo, axis=0)  # 各音箱同一个时间零点，先相加再对齐
    return rows + [(VAN, "stereo", f"overhead-{mic + 1}", "all", "", _trim(wave, rate)) for mic, wave in enumerate(together.T)]


def _thin(rows: list[tuple]) -> list[tuple]:
    """每辆车最多 200 条。车载音响较少，先留它（最多一半），其余给人嘴位置，各自均匀抽样。"""
    kept = []
    for car in sorted({row[0] for row in rows}):
        stereo, mouth = ([row for row in rows if row[:2] == (car, kind)] for kind in ("stereo", "mouth"))
        for pool, quota in ((stereo, PER_CAR // 2), (mouth, PER_CAR - min(len(stereo), PER_CAR // 2))):
            index = np.linspace(0, len(pool) - 1, min(len(pool), quota)).round().astype(int)
            kept += [pool[i] for i in index]
    return kept


def _driving() -> list[tuple]:
    """每个“车型、车速、车窗”状态一段，取开头 15 秒。"""
    found = []
    for path in sorted(CAVEMOVE.glob("*/*/noise/*.wav")):
        speed, window = re.match(r"s(\d+)_(w\d)", path.stem).groups()
        found.append((path.parts[-4], speed, window, path, slice(None)))
    with zipfile.ZipFile(MCVAMPIRE) as archive:
        for name in sorted(name for name in archive.namelist() if name.startswith("driving_noise/") and name.endswith(".wav")):
            found.append((VAN, Path(name).stem[:-3], "车窗未注明", io.BytesIO(archive.read(name)), VAN_MICS))
    rows = []
    for car, speed, window, source, mics in found:
        waves, rate = sf.read(source, always_2d=True)
        waves = soxr.resample(waves[:NOISE_S * rate, mics], rate, SAMPLE_RATE, quality="VHQ")
        session = f"{car}_{speed}kmh_{window}"
        rows.append((f"{session}_0000000", session, _split(car), _flac(np.clip(waves, -1, 1))))
    return rows


def build(log=print) -> None:
    """生成 car_responses.npz，并把行车噪声加进 car_noise.parquet。已有就直接复用。首次下载约 1 GB。"""
    noise = pd.read_parquet(NOISE)
    driven = noise["session"].str.contains("kmh").any()
    if RESPONSES.is_file() and driven:
        return log("车内响应和行车噪声已经准备好了")
    fetch(MCVAMPIRE, *MCVAMPIRE_SOURCE, log)
    if len([*CAVEMOVE.glob("*/*/*IRs/*.wav"), *CAVEMOVE.glob("*/*/noise/*.wav")]) < CAVEMOVE_FILES:
        fetch_members(CAVEMOVE_URL, _used, CAVEMOVE.parent, log)
    if not RESPONSES.is_file():
        rows = _thin(_cavemove() + _mcvampire())
        length = max(len(row[-1]) for row in rows)
        fields = {name: np.array([row[index] for row in rows]) for index, name in enumerate(FIELDS)}
        np.savez_compressed(RESPONSES, responses=np.stack([np.pad(row[-1], (0, length - len(row[-1]))) for row in rows]),
                            split=np.array([_split(row[0]) for row in rows]), **fields)
        log(f"车内响应 {len(rows)} 条")
    if not driven:
        extra = pd.DataFrame(_driving(), columns=noise.columns)
        pd.concat([noise, extra], ignore_index=True).to_parquet(NOISE, index=False)
        log(f"行车噪声加了 {len(extra)} 段")
