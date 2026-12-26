"""补充真人远场录音和真实音箱回放录音，存进 models/train。已有的来源直接复用。

far_live.parquet    真人在现场对着远处的麦克风说话
  HI-MIA            唤醒词“你好米雅”，1、3、5 米的环形麦克风阵列和近讲（OpenSLR 85，Apache 2.0）
  MobvoiHotwords    对智能音箱说唤醒词，1、3、5 米（OpenSLR 87，Apache 2.0）
  AMI               英语会议，桌上的单个远场麦克风（CC BY 4.0）
far_played.parquet  音箱播放 LibriSpeech，在 4 个房间用 20 个麦克风录（VOiCES，CC BY 4.0）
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
import pyarrow.parquet as pq
import soundfile as sf

from ..attacks import _open, _part
from .spoof_speech import _CPU, COLUMNS, TRAIN, _clip, _even, _patient, _Shard, _url

_SLR = "https://openslr.elda.org/resources/"
_VOICES = "https://lab41openaudiocorpus.s3.amazonaws.com/VOiCES_release.tar.gz"
_AMI = ("edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab")
_WINDOW, _HEAD, _PIECE = 32768, 65536, 4_000_000  # deflate 最多往前引用 32 KB，压缩块一般不到 64 KB；每段下载 4 MB
_METERS = {"2": "array 1m", "5": "array 3m", "6": "array 5m", "7": "near"}


def _inflate(raw: bytes) -> bytes:
    """从 gzip 中间的一段解出内容。

    开头缺少前文，所以用两种假的前文各解一遍，只保留两遍都不再有差别之后的部分，保证每个字节都是对的。"""
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")
    number = lambda skip, width: sum(bits[skip + i: skip + i + _HEAD * 8].astype(int) << i for i in range(width))
    starts = np.flatnonzero((number(0, 3) == 4) & (number(3, 5) <= 29) & (number(8, 5) <= 29))  # 动态压缩块的开头
    for start in starts:
        inflate = lambda fill, size: zlib.decompressobj(-15, zdict=bytes([fill]) * _WINDOW).decompress(
            np.packbits(bits[start: start + size], bitorder="little").tobytes())
        try:
            if len(inflate(0, _HEAD * 8)) < _HEAD // 2:
                continue
            first, second = (np.frombuffer(inflate(fill, bits.size), np.uint8) for fill in (0, 255))
        except zlib.error:
            continue
        differ = np.flatnonzero(first != second)
        return first[differ[-1] + 1 if differ.size else 0:].tobytes()
    return b""


def _members(data: bytes) -> dict[str, bytes]:
    """找到第一个完整的 tar 文件头，返回后面的 wav。第一个文件的长文件名可能缺了，跳过。"""
    found = {}
    for match in re.finditer(b"ustar", data):
        head = max(0, match.start() - 257)
        try:
            with tarfile.open(fileobj=io.BytesIO(data[head:]), mode="r:") as archive:
                for index, info in enumerate(archive):
                    if index and info.name.endswith(".wav") and head + info.offset_data + info.size <= len(data):
                        found[info.name.rpartition("/")[2]] = archive.extractfile(info).read()
        except tarfile.TarError:  # 段尾被截断，或者这里不是文件头
            pass
        if found:
            break
    return found


def _sample(url: str, places: int, wanted: Callable[[str], bool], log) -> dict[str, bytes]:
    """在很大的 tar.gz 里均匀取若干段，返回 {文件名: 音频}。不用下载整包。"""
    starts = np.linspace(0, _part(url, 0, 1)[1] - _PIECE, places, endpoint=False).astype(np.int64).tolist()

    def fetch(start: int) -> dict[str, bytes]:
        raw = _patient(lambda: _part(url, start, start + _PIECE)[0])
        with _CPU:
            found = _members(_inflate(raw))
        return {name: _clip(data, name) for name, data in found.items() if wanted(name)}

    clips = {}
    with ThreadPoolExecutor(8) as pool:
        for index, part in enumerate(pool.map(fetch, starts), 1):
            clips |= part
            if index % 50 == 0:
                log(f"{url.rpartition('/')[2]}：{index}/{places} 段，{len(clips)} 条")
    return clips


def himia(log=print) -> pd.DataFrame:
    """只要安静环境下说的：背景里的电视和音乐也是音箱放的，会让标注变得含糊。

    每人依次用正常、快、慢、正常语速说，最后换一次环境：训练集只有最后 20 句安静，开发集只有最后 20 句吵。"""
    with tarfile.open(fileobj=io.BytesIO(_open(_SLR + "85/filename_mapping.tar.gz")[0])) as archive:
        names = pd.concat([pd.read_csv(archive.extractfile(f"{part}_filename_mapping.txt"), sep=" ", names=["file", "new"])
                           for part in ("train", "dev")], ignore_index=True)["file"]
    takes = names.str.extract(r"(?P<channel>SV(?P<who>\d+)_.+)_(?P<speed>\w)(?P<number>\d+)\.wav").astype({"who": int, "number": int})
    slow = takes[takes["speed"] == "S"].groupby("channel")["number"].max()
    last = takes["number"] > takes["channel"].map(slow)
    quiet = set(names[last == (takes["who"] <= 254)]).__contains__
    clips = _sample(_SLR + "85/train.tar.gz", 400, quiet, log) | _sample(_SLR + "85/dev.tar.gz", 80, quiet, log)
    rows = pd.DataFrame({"file": list(clips)})
    parts = rows["file"].str.split("_").str
    rows = rows.assign(item_id="himia_" + rows["file"].str.removesuffix(".wav"), source="HI-MIA", lang="zh",
                       speaker="himia_" + parts[0], device=parts[1].map(_METERS), data=rows["file"].map(clips))
    return _even(_even(rows, ["speaker", "device"], len(rows)).groupby("speaker").head(60), ["speaker", "device"], 4500)


def mobvoi(log=print) -> pd.DataFrame:
    """只要唤醒词部分。非唤醒词部分没说明是不是真人现场说的，不用。优先取没放背景声的。"""
    with tarfile.open(fileobj=io.BytesIO(_open(_SLR + "87/mobvoi_hotword_dataset_resources.tgz")[0])) as archive:
        notes = [row for info in archive if "/p_" in info.name for row in json.load(archive.extractfile(info))]
    notes = pd.DataFrame(notes).set_index("utt_id")
    clips = _sample(_SLR + "87/mobvoi_hotword_dataset.tgz", 400, lambda name: name.removesuffix(".wav") in notes.index, log)
    rows = notes.loc[[name.removesuffix(".wav") for name in clips]].assign(data=list(clips.values())).reset_index()
    noise = (rows["noise_type"] + " " + rows["noise_volume"]).where(rows["noise_volume"] != "00db", "安静")
    rows = rows.assign(item_id="mobvoi_" + rows["utt_id"], source="MobvoiHotwords", lang="zh",
                       speaker="mobvoi_" + rows["speaker_id"], device="智能音箱 " + rows["distance"] + " " + noise)
    calm, noisy = rows[noise == "安静"], rows[noise != "安静"]
    return pd.concat([calm, _even(noisy, ["device"], max(0, 4000 - len(calm)))]).groupby("speaker").head(60)


def _alone(rows: pd.DataFrame) -> pd.DataFrame:
    """1 到 6 秒，而且和同一场会议里别人的话没有重叠的句子。"""
    rows = rows.sort_values(["meeting", "begin"], ignore_index=True)
    before = rows.groupby("meeting")["end"].cummax().groupby(rows["meeting"]).shift().fillna(-1)
    after = rows.groupby("meeting")["begin"].shift(-1).fillna(np.inf)
    return rows[(rows["begin"] >= before + 0.1) & (rows["end"] + 0.1 <= after) & (rows["end"] - rows["begin"]).between(1, 6)]


def ami(log=print) -> pd.DataFrame:
    def shard(index: int) -> pq.ParquetFile:
        return pq.ParquetFile(_Shard(_url(_AMI, f"sdm/train-{index:05d}-of-00027.parquet")), pre_buffer=True)

    def fetch(place: tuple[int, int]) -> dict[str, bytes]:
        table = shard(place[0]).read_row_group(place[1], columns=["audio_id", "audio"]).to_pandas()
        return {key: _clip(audio["bytes"], key) for key, audio in zip(table["audio_id"], table["audio"]) if key in wanted}

    with ThreadPoolExecutor(6) as pool:
        lists = pool.map(lambda index: _patient(lambda: shard(index).read(columns=["audio_id"]).to_pandas()), range(27))
        rows = pd.concat([table.assign(shard=index, group=table.index // 100) for index, table in enumerate(lists)])  # 每组 100 行
        parts = rows["audio_id"].str.split("_").str
        rows = _alone(rows.assign(meeting=parts[1], speaker="ami_" + parts[3], begin=parts[4].astype(int) / 100,
                                  end=parts[5].astype(int) / 100))
        places = _even(rows.drop_duplicates(["shard", "group"]), ["meeting"], 160)[["shard", "group"]]
        rows = _even(rows.merge(places), ["speaker"], 1200).groupby("speaker").head(60)
        log(f"AMI：读取 {len(places)} 段，选出 {len(rows)} 条")
        wanted, clips = set(rows["audio_id"]), {}
        for part in pool.map(lambda place: _patient(lambda: fetch(place)), sorted(set(zip(rows["shard"], rows["group"])))):
            clips |= part
    return rows.assign(item_id="ami_" + rows["audio_id"], source="AMI", lang="en", device="会议桌阵列单麦（距离未标注）",
                       data=rows["audio_id"].map(clips))


def voices(log=print) -> pd.DataFrame:
    clips = _sample(_VOICES, 450, lambda name: re.search(r"-rm\d-\w+-sp\d+", name) is not None, log)
    rows = pd.DataFrame({"file": list(clips), "data": list(clips.values())})
    names = r"-(?P<room>rm\d)-(?P<noise>\w+)-(?P<who>sp\d+)-.*-(?P<mic>mc\d+)-(?P<kind>\w+)-(?P<place>\w+)-dg"
    rows = rows.join(rows["file"].str.extract(names))
    device = "音箱播放 → " + rows["room"] + " " + rows["mic"] + " " + rows["kind"] + " " + rows["place"]
    rows = rows.assign(item_id="voices_" + rows["file"].str.removesuffix(".wav"), source="VOiCES", lang="en",
                       speaker="voices_" + rows["who"], device=device + " 背景" + rows["noise"])
    return _even(rows, ["room", "mic", "noise"], 3500)


def _append(name: str, rows: pd.DataFrame, played: int, log) -> None:
    """和已有的来源合在一起存，每完成一个来源就能用。"""
    path, part = TRAIN / f"{name}.parquet", TRAIN / f"{name}.part"
    rows = rows.assign(system="", synthetic=0, played=played, split="train")[COLUMNS]
    table = pd.concat([pd.read_parquet(path), rows] if path.is_file() else [rows], ignore_index=True)
    shortest = rows["data"].map(lambda data: sf.info(io.BytesIO(data)).duration).min()
    if rows.isna().any().any() or shortest < 0.3 or table["item_id"].duplicated().any():
        raise RuntimeError("有录音缺信息、太短或者编号重复，没有保存")
    table.astype({"synthetic": "int8", "played": "int8"}).to_parquet(part, index=False)
    part.replace(path)
    log(f"{name}.parquet：新增 {len(rows)} 条，共 {len(table)} 条")


def build(log=print) -> None:
    """依次准备各来源。某个来源失败不影响其他来源，重新运行会接着做没完成的。"""
    TRAIN.mkdir(parents=True, exist_ok=True)
    failed, made = [], {name: TRAIN / f"{name}.parquet" for name in ("far_live", "far_played")}
    for source, make, name in (("HI-MIA", himia, "far_live"), ("MobvoiHotwords", mobvoi, "far_live"),
                               ("VOiCES", voices, "far_played"), ("AMI", ami, "far_live")):
        if made[name].is_file() and source in set(pd.read_parquet(made[name], columns=["source"])["source"]):
            log(f"{source} 已存在，直接使用")
            continue
        try:
            _append(name, make(log), int(name == "far_played"), log)
        except (RuntimeError, OSError) as exc:
            failed.append(source)
            log(f"{source} 没有完成：{exc}")
    if failed:
        raise RuntimeError(f"还缺 {'、'.join(failed)}，请检查网络后重新运行")
