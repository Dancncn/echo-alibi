"""补充真人直接对着手机说话的录音，存进 models/train/phone_live.parquet。已有的来源直接复用。

用来避免模型把手机的自动增益、降噪和频响当成“音箱播放”。三个来源的许可都是 CC BY-NC-ND 4.0，只能用于非商业研究。

ST-CMDS     “在安静的室内用手机录制”，每条都标了手机型号或 iOS（OpenSLR 38）
MAGICDATA   “采集方式为手机录音，涵盖多种类型的安卓手机”，含家居控制和音乐搜索（OpenSLR 68）
Primewords  “用智能手机录制”，没有标型号（OpenSLR 47）
"""

from __future__ import annotations

import io
import json
import re
import tarfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

from ..attacks import _part
from ..config import MODELS
from .far_speech import _PIECE, _SLR, _append, _inflate, _members
from .spoof_speech import _CPU, TRAIN, _clip, _patient

_MODEL = re.compile(rb"\nSCD PT-0*(\d+)\r?\n.{0,200}?\nMIT ([^\r\n]+)", re.DOTALL)  # ST-CMDS 的说话人和手机型号


def _gather(name: str, places: int, wanted: Callable[[str], bool], log) -> tuple[pd.DataFrame, dict[str, str]]:
    """在 tar.gz 里均匀取若干段，留下 1 到 6 秒的录音。返回 (录音, {说话人: 手机型号})，型号只有 ST-CMDS 有。"""
    url = _SLR + name
    starts = np.linspace(0, _part(url, 0, 1)[1] - _PIECE, places, endpoint=False).astype(np.int64).tolist()

    def fetch(start: int) -> tuple[list[tuple], dict[str, str]]:
        raw = _patient(lambda: _part(url, start, start + _PIECE)[0])
        with _CPU:
            data = _inflate(raw)
            found = [(file, wav, sf.info(io.BytesIO(wav)).duration) for file, wav in _members(data).items() if wanted(file)]
        phones = {who.decode() + ("I" if phone.strip() == b"IOS" else "A"): phone.decode("utf-8", "replace").strip()
                  for who, phone in _MODEL.findall(data)}
        return [(file, _clip(wav, file), seconds) for file, wav, seconds in found if 1 <= seconds <= 6], phones

    rows, phones = [], {}
    with ThreadPoolExecutor(6) as pool:
        for index, (part, models) in enumerate(pool.map(fetch, starts), 1):
            rows, phones = rows + part, phones | models
            if index % 40 == 0:
                log(f"{name}：{index}/{places} 段，{len(rows)} 条")
    return pd.DataFrame(rows, columns=["file", "data", "seconds"]).drop_duplicates("file"), phones


def _pick(rows: pd.DataFrame, limit: int) -> pd.DataFrame:
    """每人轮流取，先取 3 秒以内的短句，每人最多 25 条。"""
    rows = rows.sample(frac=1, random_state=0).assign(long=lambda table: table["seconds"] > 3).sort_values("long", kind="stable")
    turn = rows.groupby("speaker").cumcount()
    return rows.loc[turn[turn < 25].sort_values(kind="stable").index[:limit]]


def st_cmds(log=print) -> pd.DataFrame:
    """文件名里 P 后面是说话人编号，A 是安卓，I 是 iOS。两边各自编号，所以要连字母一起看。"""
    rows, phones = _gather("38/ST-CMDS-20170001_1-OS.tar.gz", 160, lambda name: True, log)
    who = rows["file"].str.extract(r"P0*(\d+)([AI])")
    system = who[1].map({"A": "Android", "I": "iOS"})
    model = (who[0] + who[1]).map(phones).fillna("型号未知")
    return _pick(rows.assign(speaker="stcmds_" + who[0] + who[1], device=system.where(who[1] == "I", system + " " + model)), 3000)


def magicdata(log=print) -> pd.DataFrame:
    """剔除本项目的测试集 CFAD 里出现过的说话人。"""
    labels = pd.read_parquet(MODELS / "reference" / "cfad_labels.parquet", columns=["utterance_id"])["utterance_id"]
    tested = set(labels.str.extract(r"magicread_(\d+_\d+)_")[0].dropna())
    owner = lambda name: "_".join(name.split("_")[:2])
    rows, _ = _gather("68/train_set.tar.gz", 240, lambda name: owner(name) not in tested, log)
    return _pick(rows.assign(speaker="magicdata_" + rows["file"].map(owner), device="Android"), 3000)


def primewords(log=print) -> pd.DataFrame:
    """说话人写在压缩包开头的清单里。"""
    head = zlib.decompressobj(31).decompress(_part(_SLR + "47/primewords_md_2018_set1.tar.gz", 0, 8_000_000)[0])
    with tarfile.open(fileobj=io.BytesIO(head)) as archive:
        people = next(json.load(archive.extractfile(info)) for info in archive if info.name.endswith(".json"))
    people = {row["file"]: row["user_id"] for row in people}
    rows, _ = _gather("47/primewords_md_2018_set1.tar.gz", 240, people.__contains__, log)
    return _pick(rows.assign(speaker="primewords_" + rows["file"].map(people), device="phone"), 3000)


def build(log=print) -> None:
    """依次准备各来源，每完成一个就存一次。某个来源失败不影响其他来源，重新运行会接着做没完成的。"""
    TRAIN.mkdir(parents=True, exist_ok=True)
    path, failed = TRAIN / "phone_live.parquet", []
    for source, make in (("ST-CMDS", st_cmds), ("MAGICDATA", magicdata), ("Primewords", primewords)):
        if path.is_file() and source in set(pd.read_parquet(path, columns=["source"])["source"]):
            log(f"{source} 已存在，直接使用")
            continue
        try:
            rows = make(log)
            key = source.lower().replace("-", "") + "_" + rows["file"].str.removesuffix(".wav")
            _append("phone_live", rows.assign(item_id=key, source=source, lang="zh"), 0, log)
        except (RuntimeError, OSError) as exc:
            failed.append(source)
            log(f"{source} 没有完成：{exc}")
    if failed:
        raise RuntimeError(f"还缺 {'、'.join(failed)}，请检查网络后重新运行")
