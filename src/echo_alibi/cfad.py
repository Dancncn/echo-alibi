"""用 CFAD 中文公开数据做两件事，都不需要自己的录音。

verify：发布方公开了两个模型的逐条分数，拿同一批音频自己跑一遍，对得上才说明本机推理没错。
bench：把播放链路的每种变化单独加上去，看模型从哪一步开始分不开真人和合成。
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import soundfile as sf

from .audio import BadAudio, prepare, to_16k
from .channel import STAGES, simulate
from .config import MODELS, SAMPLE_RATE
from .judge import Thresholds
from .metrics import eer, separation
from .models import _CFAD, REFERENCE, missing
from .scorers import ANTI_SPOOF, AntiSpoof, load_detectors

_PUBLIC = tuple(name for name in ANTI_SPOOF if name != "robust")  # 只有公开模型才有公开分数可以核对
_REF = MODELS / "reference"
_SUBSET = _REF / "cfad_subset.parquet"
COMMAND_S = 1.2  # 截到接近口令的长度，和初始阈值的来源一致


def published() -> pd.DataFrame:
    """全部 62,999 条的标签和公开分数，风险已取反。"""
    if missing(REFERENCE):
        raise FileNotFoundError("缺少 CFAD 参考文件，请先运行 echo-alibi fetch")
    table = pd.read_parquet(_REF / "cfad_labels.parquet").rename(columns={"utterance_id": "id"})
    for name in _PUBLIC:
        scores = pd.read_csv(_REF / f"cfad_scores_{name}.txt", sep=" ", names=["id", "bona"])
        table = table.merge(scores.assign(**{name: -scores["bona"]})[["id", name]], on="id")
    return table


def subset(per_group: int = 40, log=print) -> pd.DataFrame:
    """从每个数据分片各读一个行组，按真假各取若干条。只下载需要的部分，结果缓存在本地。"""
    if _SUBSET.is_file():
        return pd.read_parquet(_SUBSET)
    import json

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    repo, revision = _CFAD
    fs, parts, rng = HfFileSystem(), [], np.random.default_rng(0)
    shards = sorted(fs.glob(f"datasets/{repo}@{revision}/data/test-*.parquet"))
    for index, shard in enumerate(shards):
        with fs.open(shard, "rb", block_size=1 << 20) as handle:
            reader = pq.ParquetFile(handle)
            rows = reader.read_row_group(int(rng.integers(reader.num_row_groups))).to_pandas()
        rows["id"] = rows["notes"].map(lambda text: json.loads(text)["utterance_id"])
        rows["flac"] = rows["audio"].map(lambda item: item["bytes"])
        parts.append(rows[["id", "label", "flac"]])
        log(f"CFAD 分片 {index + 1}/{len(shards)}：读到 {len(rows)} 条")
    pool = pd.concat(parts, ignore_index=True)
    picked = pd.concat([
        rows.sample(min(per_group * len(shards) // 2, len(rows)), random_state=0)
        for _, rows in pool.groupby("label")
    ], ignore_index=True)
    picked.to_parquet(_SUBSET)
    return picked


def verify(log=print) -> pd.DataFrame:
    """返回每个模型的核对结果；分数对不上时由调用方报错。"""
    everything, picked = published(), subset(log=log)
    table = picked[["id", "label", "flac"]].merge(everything.drop(columns="label"), on="id")
    spoof = table["label"].astype(int).to_numpy() == 1
    waves = [sf.read(io.BytesIO(data), dtype="float32") for data in table["flac"]]
    rows = []
    for name in _PUBLIC:
        model = AntiSpoof(name)
        mine = np.array([model.risk(wave) for wave, _ in waves])
        treated = np.full(len(waves), np.nan)
        for index, (wave, rate) in enumerate(waves):
            try:
                treated[index] = model.risk(prepare(wave, rate).wave)
            except BadAudio:
                pass
        usable = ~np.isnan(treated)
        full = everything["label"].to_numpy() == 1
        rows.append({
            "模型": name,
            "设备": model.device,
            "条数": len(table),
            "与公开分数最大差": float(np.abs(mine - table[name].to_numpy()).max()),
            "全集EER": eer(everything[name][~full], everything[name][full])[0],
            "子集EER_官方处理": eer(mine[~spoof], mine[spoof])[0],
            "子集EER_本项目处理": eer(treated[usable & ~spoof], treated[usable & spoof])[0],
            "本项目处理后阈值": eer(treated[usable & ~spoof], treated[usable & spoof])[1],
            "不可用条数": int((~usable).sum()),
        })
        log(f"{name} 核对完成")
    return pd.DataFrame(rows)


def bench(log=print) -> pd.DataFrame:
    """每种变化、每个模型一行：等错误率，以及沿用初始阈值时的误伤和漏判。"""
    picked, limits, rows = subset(log=log), Thresholds(), []
    detectors = {name: model for name, model in load_detectors().items() if name in ANTI_SPOOF}
    clips = [(*sf.read(io.BytesIO(data), dtype="float32"), int(label) == 1)
             for data, label in zip(picked["flac"], picked["label"])]
    for stage, title in STAGES.items():
        waves, labels = [], []
        for index, (wave, rate, is_spoof) in enumerate(clips):
            try:
                clip = prepare(simulate(stage, to_16k(wave, rate), index), SAMPLE_RATE)
            except BadAudio:
                continue
            waves.append(clip.wave[: int(COMMAND_S * SAMPLE_RATE)])
            labels.append(is_spoof)
        spoof = np.array(labels)
        for name, detector in detectors.items():
            risk = np.array([detector.risk(wave) for wave in waves])
            result = separation(risk[~spoof], risk[spoof])
            rows.append({
                "条件": title, "模型": name, "真人": result.n_negative, "合成": result.n_positive,
                "等错误率": result.eer, "区间下限": result.low, "区间上限": result.high,
                "误伤": float((risk[~spoof] >= limits.risk[name]).mean()),
                "漏判": float((risk[spoof] < limits.risk[name]).mean()),
            })
        log(f"{title} 测完，可用 {len(waves)} 条")
    return pd.DataFrame(rows)
