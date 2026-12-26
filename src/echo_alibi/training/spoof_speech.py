"""准备训练和测试用的合成语音、音箱重录语音，存进 models/train。已有的文件直接复用。

replaydf     别人的真人和合成语音，用真实音箱重录，附实测响应（ReplayDF，CC BY-NC 4.0）
decro        中文真人和合成（DECRO，CC BY 4.0）
asvspoof2017 真人短句，以及用真实设备播放再录的版本（ASVspoof 2017 V2，CC BY-NC 4.0）
mlaad        英语和德语合成，79 组合成工具和语言（MLAAD-tiny，CC BY-NC 4.0；里面没有中文）
"""

from __future__ import annotations

import io
import json
import time
import zipfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Semaphore
from urllib.parse import quote

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi
from scipy.sparse.csgraph import connected_components

from ..attacks import _DATASHARE, _REPLAYDF, PUBLIC, Archive, _decode, _hub_files, _open, _RemoteFile, measured_chains
from ..audio import to_16k
from ..config import MODELS, SAMPLE_RATE

TRAIN, MAX_S = MODELS / "train", 6.0
COLUMNS = ["item_id", "source", "speaker", "device", "system", "synthetic", "played", "lang", "split", "data"]
_DECRO = ("SpeechAntiSpoofingBenchmarks/DECRO", "e0675905c3d8bf185f7e403052131e5c7f2c3fcc")
_MLAAD = ("mueller91/MLAAD-tiny", "9143e5ea709575ebab6bec52840a1043aada7bb1")
_ASVSPOOF = {"train": "4c7e2262-fe78-497e-839f-0ceabbbf2d1e", "eval": "77c52086-76ed-4517-a72a-cc94e54a2c0a"}
_CPU = Semaphore(4)  # 下载可以 8 个一起，解码和压缩最多占 4 个线程


def _url(repo: tuple[str, str], name: str) -> str:
    return f"https://huggingface.co/datasets/{repo[0]}/resolve/{repo[1]}/{quote(name)}"


def _patient(read: Callable):
    """下载几千个小文件时可能被限速，多等一会儿再试。"""
    for wait in (30, 90, 180):
        try:
            return read()
        except (RuntimeError, OSError):
            time.sleep(wait)
    return read()


def _even(table: pd.DataFrame, by: list[str], limit: int, seed: int = 0) -> pd.DataFrame:
    """各组轮流取，直到取满。小组取完后，名额自动让给其他组。"""
    mixed = table.sample(frac=1, random_state=seed)
    return mixed.loc[mixed.groupby(by).cumcount().sort_values(kind="stable").index[:limit]]


def _clip(data: bytes, item_id: str) -> bytes:
    """转成 16 kHz 单声道 16 位 FLAC，超过 6 秒的随机截一段。"""
    with _CPU:
        wave, size = to_16k(*_decode(data)), int(MAX_S * SAMPLE_RATE)
        wave = wave[np.random.default_rng(zlib.crc32(item_id.encode())).integers(max(1, wave.size - size + 1)):][:size]
        buffer = io.BytesIO()
        sf.write(buffer, wave, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        return buffer.getvalue()


def _save(name: str, plan: pd.DataFrame, read: Callable[[str], bytes], log) -> None:
    """按清单逐条下载并落盘。清单的 file 列交给 read，其余缺的列填默认值。"""
    plan = pd.DataFrame({"speaker": "", "device": "", "system": "", "split": "train"}, index=plan.index).assign(**plan)
    if plan["item_id"].duplicated().any():
        raise RuntimeError(f"{name} 的清单里有重复编号")
    log(f"{name}：下载 {len(plan)} 条")
    data = []
    with ThreadPoolExecutor(8) as pool:
        for clip in pool.map(lambda file, key: _clip(_patient(lambda: read(file)), key), plan["file"], plan["item_id"]):
            data.append(clip)
            if len(data) % 500 == 0:
                log(f"{name}：{len(data)}/{len(plan)}")
    part = TRAIN / f"{name}.part"
    plan.assign(data=data)[COLUMNS].astype({"synthetic": "int8", "played": "int8"}).to_parquet(part, index=False)
    part.replace(TRAIN / f"{name}.parquet")


def _split_devices(devices: dict[str, tuple[str, str]]) -> dict[str, str]:
    """共用过音箱或麦克风的设备连成一片，最大的一片用来训练，其余测试。这样两边的音箱和麦克风都不重合。"""
    table = pd.DataFrame(devices, index=["speaker", "mic"]).T
    table["speaker"] = table["speaker"].str.replace(r" \(\d+cm\)$", "", regex=True)  # 同一个音箱，只是摆放距离不同
    links = pd.get_dummies(table).to_numpy(int)
    _, island = connected_components(links @ links.T)
    return dict(zip(table.index, np.where(island == np.bincount(island).argmax(), "train", "test")))


@lru_cache(maxsize=1)
def _replaydf_plan() -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    """返回 (抽样清单, 每组设备归哪边, 测试集用到的原句文件名)。"""
    files = pd.DataFrame({"file": [name for name in _hub_files() if name.startswith("wav/") and name.endswith(".wav")]})
    parts = files["file"].str.split("/").str
    files = files.assign(uid=parts[1], label=parts[2], lang=parts[-2], name=parts[-1],
                         system=parts[3].where(parts[2] == "spoof", ""))
    uids = sorted(files["uid"].unique())
    with ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda name: _patient(lambda: _open(_url(_REPLAYDF, name))[0]).decode("utf-8-sig"),
                              [f"aux/{uid}/info.txt" for uid in uids] + [f"wav/{uid}/meta.csv" for uid in uids]))
    devices = {uid: tuple(map(str.strip, text.strip().splitlines())) for uid, text in zip(uids, texts)}
    sides = _split_devices(devices)
    # 0129dbe27753 的 meta.csv 误放成了别组的，所以设备以 info.txt 为准，原句按去掉编号的路径对应
    meta = pd.concat([pd.read_csv(io.StringIO(text), sep="|") for text in texts[len(uids):]])
    files["origin"] = files["file"].str[17:].map(dict(zip(meta["recorded_file"].str[17:], meta["original_file"])))
    reader = files["origin"].str.extract(r"/(?:male|female)/([^/]+)/")[0].fillna("")  # mix 是多人合读，分不出是谁
    files = files.assign(
        split=files["uid"].map(sides), source="ReplayDF", played=1, synthetic=(files["label"] == "spoof").astype(int),
        speaker=reader.where(files["label"] != "spoof", ""), device=files["uid"].map(lambda uid: " → ".join(devices[uid])),
        item_id="replaydf_" + files["uid"].str.cat(files[["label", "system", "lang", "name"]], "_").str.removesuffix(".wav"))
    def pick(rows: pd.DataFrame, each: int) -> pd.DataFrame:
        groups = rows.groupby(["uid", "label"])
        return pd.concat([_even(group, ["lang", "system"], each, seed) for seed, (_, group) in enumerate(groups)])
    test = pick(files[files["split"] == "test"], 6)
    # 文件名由原句决定，同一句话在各组设备、真人和合成之间同名；测试用过的句子不再参与训练
    train = pick(files[(files["split"] == "train") & ~files["name"].isin(test["name"])], 20)
    return pd.concat([train, test], ignore_index=True), sides, set(test["origin"].str.split("/").str[-1])


def replaydf(log=print) -> None:
    _save("replaydf", _replaydf_plan()[0], lambda name: _open(_url(_REPLAYDF, name))[0], log)


def replaydf_chains(log=print) -> None:
    chains, sides = measured_chains(log), _replaydf_plan()[1]
    np.savez_compressed(TRAIN / "replaydf_chains.npz", names=[chain.name for chain in chains],
                        responses=np.stack([chain.response for chain in chains]),
                        snr_db=[chain.snr_db for chain in chains], split=[sides[chain.name] for chain in chains])


class _Shard(_RemoteFile):
    def readable(self) -> bool:  # pyarrow 要先确认能读
        return True


def decro(log=print) -> None:
    """中文部分。语言和合成工具写在 notes 列里。剔除本项目 CFAD 测试子集里出现过的说话人。"""
    def shard(index: int) -> pq.ParquetFile:
        return pq.ParquetFile(_Shard(_url(_DECRO, f"data/test-{index:05d}-of-00008.parquet")))

    def listing(index: int) -> pd.DataFrame:
        reader = shard(index)
        sizes = [reader.metadata.row_group(group).num_rows for group in range(reader.num_row_groups)]
        rows = reader.read(columns=["path", "label", "notes"]).to_pandas()
        return rows.assign(shard=index, group=np.repeat(range(len(sizes)), sizes))

    with ThreadPoolExecutor(8) as pool:
        rows = pd.concat(pool.map(listing, range(8)), ignore_index=True)
    rows = rows.join(pd.DataFrame(rows["notes"].map(json.loads).tolist())).query("language == 'ch'")
    owner = r"(BAC009S\d{4}|SSB\d{4})"  # AISHELL 的说话人编号，合成语音的文件名里也带着
    tested = pd.read_parquet(MODELS / "reference" / "cfad_subset.parquet")["id"].str.extract(owner)[0].dropna()
    rows = rows[~rows["path"].str.extract(owner)[0].isin(tested)]
    plan = pd.concat([_even(rows[rows["label"] == label], ["system_id"], limit) for label, limit in ((0, 3000), (1, 5000))])
    plan = plan.assign(item_id="decro_" + plan["utterance_id"], file=plan["path"], source="DECRO", lang="zh", played=0,
                       synthetic=plan["label"], system=plan["system_id"].where(plan["label"] == 1, ""),
                       speaker=(plan["system_id"] + "_" + plan["speaker_id"]).where(plan["speaker_id"] != "unknown", ""))

    def fetch(place: tuple[int, int]) -> dict[str, bytes]:
        table = shard(place[0]).read_row_group(place[1], columns=["path", "audio"]).to_pandas()
        return {path: audio["bytes"] for path, audio in zip(table["path"], table["audio"]) if path in wanted}

    wanted, clips, places = set(plan["path"]), {}, sorted(set(zip(plan["shard"], plan["group"])))
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(lambda place: _patient(lambda: fetch(place)), places):
            clips |= part
    _save("decro", plan, clips.__getitem__, log)


def asvspoof2017(log=print) -> None:
    """训练和评估部分。开发集已经用来测试，和它用过同一播放设备或录音设备的回放都剔除。"""
    names = ["file", "label", "speaker", "phrase", "place", "player", "recorder"]
    with zipfile.ZipFile(PUBLIC / "protocol_V2.zip") as archive:
        tables = {part: pd.read_csv(archive.open(f"protocol_V2/ASVspoof2017_V2_{part}.{kind}.txt"), sep=r"\s+", names=names)
                  for part, kind in (("dev", "trl"), ("train", "trn"), ("eval", "trl"))}
    dev, rows = tables["dev"], pd.concat([tables[part].assign(part=part) for part in _ASVSPOOF], ignore_index=True)
    if set(rows["speaker"]) & set(dev["speaker"]):
        raise RuntimeError("ASVspoof 2017 的说话人和开发集重合，不能用来训练")
    spoof = rows[(rows["label"] == "spoof") & ~rows["player"].isin(dev["player"]) & ~rows["recorder"].isin(dev["recorder"])]
    plan = pd.concat([rows[rows["label"] == "genuine"], _even(spoof, ["player", "recorder"], 6000)])
    played = plan["label"] == "spoof"
    plan = plan.assign(item_id=plan["file"].str.removesuffix(".wav"), source="ASVspoof 2017", lang="en", synthetic=0,
                       played=played, device=("播放 " + plan["player"] + " → 录音 " + plan["recorder"]).where(played, ""))
    zips = {part[0].upper(): Archive(_DATASHARE.format(bitstream)) for part, bitstream in _ASVSPOOF.items()}
    _save("asvspoof2017", plan, lambda name: zips[name[0]].read(zips[name[0]].wavs[name.removesuffix(".wav")]), log)


def mlaad(log=print) -> None:
    """只取合成语音。和 ReplayDF 测试集念同一句的剔除。"""
    files = pd.DataFrame({"file": HfApi().list_repo_files(_MLAAD[0], repo_type="dataset", revision=_MLAAD[1])})
    files = files[files["file"].str.fullmatch(r"fake/.+\.wav")]
    parts = files["file"].str.split("/").str
    files = files.assign(lang=parts[1], system=parts[2], name=parts[-1], source="MLAAD", synthetic=1, played=0)
    plan = _even(files[~files["name"].isin(_replaydf_plan()[2])], ["system", "lang"], 5000)
    plan["item_id"] = "mlaad_" + plan["lang"] + "_" + plan["system"] + "_" + plan["name"].str.removesuffix(".wav")
    _save("mlaad", plan, lambda name: _open(_url(_MLAAD, name))[0], log)


def build(log=print) -> None:
    """依次准备各数据集。某个来源失败不影响其他来源，重新运行会接着做没完成的。"""
    TRAIN.mkdir(parents=True, exist_ok=True)
    failed = []
    for make in (replaydf, replaydf_chains, decro, asvspoof2017, mlaad):
        name = make.__name__ + (".npz" if make is replaydf_chains else ".parquet")
        if (TRAIN / name).is_file():
            log(f"{name} 已存在，直接使用")
            continue
        try:
            make(log)
        except (RuntimeError, OSError) as exc:
            failed.append(name)
            log(f"{name} 没有完成：{exc}")
    if failed:
        raise RuntimeError(f"还缺 {'、'.join(failed)}，请检查网络后重新运行")
