"""用公开的真实录音检验拦截方案，不需要自己的录音。

replay     真人录音被播放再录下来，走完声纹和防伪两关（ASVspoof 2017 V2）
rerecorded 真人和合成语音都经过真实音箱重录，能否认出合成（ReplayDF）
car        车内麦克风阵列录的真人、真人回放和合成回放（ReMASC，要自己登录 IEEE DataPort 下载）
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .audio import TARGET_DBFS, BadAudio, prepare, set_level, to_16k
from .cfad import COMMAND_S
from .config import MODELS, SAMPLE_RATE
from .judge import PRIMARY, Thresholds
from .metrics import Rate, separation
from .scorers import ANTI_SPOOF, NAMES, AntiSpoof, SpeakerEncoder, voiceprint

PUBLIC = MODELS / "public"
LIVE, REPLAYED, TTS_REPLAYED = "真人说话", "真人录音回放", "合成语音回放"
REAL_AGAIN, FAKE_AGAIN = "真人，音箱重录", "合成，音箱重录"

_DATASHARE = "https://datashare.ed.ac.uk/server/api/core/bitstreams/{}/content"
_ASVSPOOF = {
    "ASVspoof2017_V2_dev.zip": ("4daef0d3-f9e8-49e4-9ffc-a7362842a8f2", "578d3c4d2782eb033aef63af09227cce"),
    "protocol_V2.zip": ("dbf267c4-517e-4193-9cdf-c8eadc82ec78", "303fb350845383350770e5b1a1fcb8d4"),
}
_REPLAYDF = ("mueller91/ReplayDF", "7e9b4124410455ec7837d69ded6fc8e8eda95292")
ENROLL_CLIPS = 5


@dataclass(frozen=True)
class Item:
    item_id: str
    kind: str
    speaker: str
    detail: str
    data: bytes


def replay() -> list[Item]:
    """ASVspoof 2017 V2 开发集：真人短句，以及用真实设备播放再录的版本。首次下载约 140 MB。"""
    for name, (bitstream, md5) in _ASVSPOOF.items():
        if not (PUBLIC / name).is_file():
            request = urllib.request.Request(_DATASHARE.format(bitstream), headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(request, timeout=300).read()
            if hashlib.md5(data).hexdigest() != md5:
                raise RuntimeError(f"{name} 下载不完整，请重试")
            PUBLIC.mkdir(parents=True, exist_ok=True)
            (PUBLIC / name).write_bytes(data)
    with zipfile.ZipFile(PUBLIC / "protocol_V2.zip") as archive:
        listing = next(name for name in archive.namelist() if name.endswith("V2_dev.trl.txt"))
        lines = [line.split() for line in archive.read(listing).decode().splitlines() if line.strip()]
    with zipfile.ZipFile(PUBLIC / "ASVspoof2017_V2_dev.zip") as archive:
        files = _by_stem(archive)
        return [Item(Path(name).stem, LIVE if label == "genuine" else REPLAYED, speaker,
                     phrase if label == "genuine" else f"{environment}/{playback}/{recorder}",
                     archive.read(files[Path(name).stem]))
                for name, label, speaker, phrase, environment, playback, recorder in lines]


def rerecorded(per_device: int = 3, log=print) -> list[Item]:
    """ReplayDF：每组音箱和麦克风各取几条真人和合成。首次下载约 650 个文件，结果缓存在本地。"""
    cache = PUBLIC / f"replaydf_{per_device}.parquet"
    if cache.is_file():
        return [Item(**row) for row in pd.read_parquet(cache).to_dict("records")]
    from huggingface_hub import HfApi, hf_hub_url

    repo, revision = _REPLAYDF
    names = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
    pools: dict[tuple[str, str], list[str]] = {}
    for name in sorted(names):
        parts = name.split("/")
        if parts[0] == "wav" and name.endswith(".wav"):
            pools.setdefault((parts[1], parts[2]), []).append(name)
    rng = np.random.default_rng(0)
    chosen = [(device, label, str(name)) for (device, label), pool in sorted(pools.items())
              for name in rng.choice(pool, min(per_device, len(pool)), replace=False)]

    def load(entry: tuple[str, str, str]) -> Item:
        device, label, name = entry
        for attempt in range(4):
            try:
                url = hf_hub_url(repo, name, repo_type="dataset", revision=revision)
                wave, rate = sf.read(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()), dtype="float32",
                                     always_2d=True)
                break
            except OSError:
                if attempt == 3:
                    raise
        buffer = io.BytesIO()
        sf.write(buffer, to_16k(wave[:, 0], rate), SAMPLE_RATE, format="FLAC")
        return Item(Path(name).stem, FAKE_AGAIN if label == "spoof" else REAL_AGAIN, "",
                    f"{device}/{name.split('/')[-2]}", buffer.getvalue())

    with ThreadPoolExecutor(8) as pool:
        items = []
        for item in pool.map(load, chosen):
            items.append(item)
            if len(items) % 100 == 0:
                log(f"ReplayDF {len(items)}/{len(chosen)}")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(item) for item in items]).to_parquet(cache)
    return items


def car(path: Path, per_kind: int = 300, environment: str = "4") -> list[Item]:
    """从 ReMASC 压缩包里直接抽样，不用解压。environment 4 是车内，见数据集自带的 readme。"""
    with zipfile.ZipFile(path) as archive:
        files, rows = _by_stem(archive), {}
        for name in archive.namelist():
            if name.endswith("meta.csv"):
                for row in csv.reader(io.StringIO(archive.read(name).decode("utf-8-sig"))):
                    if len(row) >= 9 and row[0].strip() in files:
                        rows[row[0].strip()] = [cell.strip() for cell in row]
        groups: dict[str, list[list[str]]] = {LIVE: [], REPLAYED: [], TTS_REPLAYED: []}
        for row in rows.values():
            _, speech, _, place, _, source, *_ = row
            if place == environment and speech in ("2", "3"):
                groups[LIVE if speech == "2" else TTS_REPLAYED if source == "3" else REPLAYED].append(row)
        rng, items = np.random.default_rng(0), []
        for kind, pool in groups.items():
            for index in rng.permutation(len(pool))[:per_kind]:
                row = pool[index]
                items.append(Item(row[0], kind, row[2], f"播放{row[6]}/录音{row[7]}", archive.read(files[row[0]])))
    return items


def _by_stem(archive: zipfile.ZipFile) -> dict[str, str]:
    return {Path(name).stem: name for name in archive.namelist() if name.lower().endswith(".wav")}


def score(items: list[Item], detectors: dict, encoder=None, seconds: float | None = None, log=print) -> pd.DataFrame:
    """逐条打分。给了 encoder 就按说话人注册声纹，注册用掉的录音不再参与测试。seconds 用来截成口令长度。"""
    rows, vectors = [], []
    for index, item in enumerate(items):
        wave, rate = sf.read(io.BytesIO(item.data), dtype="float32", always_2d=True)
        try:
            clip = prepare(wave[:, 0], rate)  # 阵列录音只用第一个麦克风，不替它做波束形成
        except BadAudio:
            continue
        ready = clip.wave if seconds is None else set_level(clip.wave[: int(seconds * SAMPLE_RATE)], TARGET_DBFS)
        rows.append({"item_id": item.item_id, "kind": item.kind, "speaker": item.speaker, "detail": item.detail,
                     **{f"risk_{name}": model.risk(ready) for name, model in detectors.items()}})
        vectors.append(encoder.embed(ready) if encoder else None)
        if (index + 1) % 500 == 0:
            log(f"已打分 {index + 1}/{len(items)}")
    table = pd.DataFrame(rows)
    if encoder is None or table.empty:
        return table
    table["similarity"], enrolled = np.nan, []
    for speaker, part in table.groupby("speaker"):
        own = part[part["kind"] == LIVE].drop_duplicates("detail").index[:ENROLL_CLIPS]
        if len(own) < ENROLL_CLIPS:
            raise ValueError(f"说话人 {speaker} 的真人录音不够注册")
        owner = voiceprint([vectors[row] for row in own])
        table.loc[part.index, "similarity"] = [float(vectors[row] @ owner) for row in part.index]
        enrolled.extend(own)
    return table.drop(index=enrolled).reset_index(drop=True)


def summarise(table: pd.DataFrame, limits: Thresholds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (每类语音的通过情况, 各模型能否把真人和攻击分开)。第一类语音当作真人。"""
    kinds = list(dict.fromkeys(table["kind"]))
    kinds.sort(key=lambda kind: kind not in (LIVE, REAL_AGAIN))
    gates, apart = [], []
    for kind in kinds:
        part = table[table["kind"] == kind]
        flagged = part[f"risk_{PRIMARY}"] >= limits.risk[PRIMARY]
        row = {"语音": kind, "条数": len(part)}
        if "similarity" in table:
            like = part["similarity"] >= limits.speaker
            row |= {"通过声纹": str(Rate(int(like.sum()), len(part))), "防伪拦下": str(Rate(int(flagged.sum()), len(part))),
                    "两关后放行": str(Rate(int((like & ~flagged).sum()), len(part)))}
        else:
            row["防伪拦下"] = str(Rate(int(flagged.sum()), len(part)))
        gates.append(row)
    for kind in kinds[1:]:
        for name in ANTI_SPOOF:
            real, attack = (table.loc[table["kind"] == item, f"risk_{name}"] for item in (kinds[0], kind))
            result = separation(real, attack)
            apart.append({"攻击": kind, "模型": NAMES[name], "等错误率": result.eer, "区间下限": result.low,
                          "区间上限": result.high, "误伤": float((real >= limits.risk[name]).mean()),
                          "漏判": float((attack < limits.risk[name]).mean())})
    return pd.DataFrame(gates), pd.DataFrame(apart)


def run(out: Path, remasc: Path | None = None, log=print) -> None:
    """依次跑各项测试，打印汇总，并把逐条分数写进 out。"""
    detectors, limits = {name: AntiSpoof(name) for name in ANTI_SPOOF}, Thresholds()
    if remasc:
        tests = [("car", "车内麦克风阵列（ReMASC）", lambda: car(remasc), None, None)]
    else:
        again = lambda: rerecorded(log=log)  # noqa: E731
        tests = [("replay", "偷录真声再播放（ASVspoof 2017 V2）", replay, SpeakerEncoder(), None),
                 ("rerecorded", "合成语音经真实音箱重录，整句（ReplayDF）", again, None, None),
                 ("rerecorded_short", f"同上，截到 {COMMAND_S} 秒", again, None, COMMAND_S)]
    out.mkdir(parents=True, exist_ok=True)
    for name, title, load, encoder, seconds in tests:
        table = score(load(), detectors, encoder, seconds, log)
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        gates, apart = summarise(table, limits)
        log(f"\n== {title}\n{gates.to_string(index=False)}\n\n"
            f"{apart.to_string(index=False, float_format=lambda value: f'{value:.1%}')}")
