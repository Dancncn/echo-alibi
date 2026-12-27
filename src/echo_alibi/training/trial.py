"""固定的检验集：每个模型都在同一批语音上打分。

里面的说话人、音箱、车、噪声，以及 DTLN 和 MetricGAN+ 降噪都没参与训练，也不用来定阈值。
真人、克隆和合成走完全相同的处理，只差有没有经过音箱。
"""

from __future__ import annotations

import io
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

from ..audio import BadAudio, prepare, read_audio
from ..cabin import Cabin, Stage, load_noise
from ..cfad import COMMAND_S, subset
from ..channel import Chain, play_through
from ..config import MODELS, SAMPLE_RATE
from ..judge import Thresholds
from ..scorers import REPLAY, AntiSpoof, Robust
from ..store import Store
from .pools import TRAIN, decode, echofake, echofake_speakers
from .threads import single_threaded

TRIAL = MODELS / "public" / "trial.parquet"
SMALL_REMASC = MODELS / "field" / "remasc_sample.zip"
DENOISED = ("wiener", "metricgan", "gtcrn", "dtln")
SNR_DB = 10.0
WHOLE_S = 4.0


@dataclass(frozen=True)
class Condition:
    title: str
    speaker: bool = False  # 先经过便携音箱
    noise: bool = False
    denoiser: str = ""
    car: str = ""  # 真车响应：mouth 是人嘴位置到麦克风，stereo 是车载音响到麦克风

    @property
    def played(self) -> bool:
        return self.speaker or self.car == "stereo"


DIRECT = (Condition("文件"), Condition("车内噪声", noise=True),
          *(Condition(f"车内噪声 + {name}", noise=True, denoiser=name) for name in DENOISED))
PLAYED = (Condition("音箱", speaker=True), Condition("音箱 + 车内噪声", speaker=True, noise=True),
          *(Condition(f"音箱 + 车内噪声 + {name}", speaker=True, noise=True, denoiser=name) for name in DENOISED))
_AFTER = ("", "gtcrn", "dtln")


def _real_car(title: str, **kind) -> tuple[Condition, ...]:
    return tuple(Condition(title + (f" + {name}" if name else ""), noise=True, denoiser=name, **kind) for name in _AFTER)


SPOKEN_IN_CAR = _real_car("真车响应，人开口", car="mouth")
PLAYED_IN_CAR = (*_real_car("真车响应，车载音响", car="stereo"), *_real_car("真车响应，便携音箱", car="mouth", speaker=True))
IN_CAR = (Condition("车内实录"), *(Condition(f"车内实录 + {name}", denoiser=name) for name in DENOISED))


@dataclass(frozen=True)
class Job:
    case: str
    item_id: str
    synthetic: int
    played: int
    wave: np.ndarray | None
    conditions: tuple[Condition, ...]
    chains: int = 1  # 每种音箱条件换几组设备


_tools: dict = {}


def _setup() -> None:
    from ..denoise import load

    data = np.load(TRAIN / "replaydf_chains.npz")
    _tools["chains"] = [Chain(str(name), response, float(snr)) for name, response, snr, split in
                        zip(data["names"], data["responses"], data["snr_db"], data["split"]) if split == "test"]
    cars = np.load(TRAIN / "car_responses.npz")
    for kind in ("mouth", "stereo"):
        usable = (cars["split"] == "test") & (cars["kind"] == kind)
        if kind == "stereo":
            usable &= cars["seat"] == "all"  # 单只音箱有的只出高频，不像真实播放
        _tools[kind] = cars["responses"][usable]
    _tools["cabin"] = Cabin(load_noise(), {name: load(name) for name in DENOISED}, SNR_DB)


def _process(job: Job) -> list[dict]:
    rows = []
    for condition in job.conditions:
        for turn in range(job.chains if condition.speaker or condition.car else 1):
            seed = zlib.crc32(f"{job.item_id}/{turn}".encode())  # 同一条语音在各条件下用同一组设备和同一段噪声
            row = {"case": job.case, "condition": condition.title, "item_id": job.item_id, "synthetic": job.synthetic,
                   "played": int(job.played or condition.played), "device": "", "rejected": "", "data": b""}
            try:
                wave = job.wave
                if condition.speaker:
                    chain = _tools["chains"][seed % len(_tools["chains"])]
                    row["device"], wave = chain.name, play_through(chain, wave, seed)
                if condition.car:
                    responses = _tools[condition.car]
                    wave = fftconvolve(wave, responses[zlib.crc32(f"{seed}".encode()) % len(responses)])
                if condition.noise or condition.denoiser:
                    stage = Stage("", highpass=True, noisy=condition.noise, denoiser=condition.denoiser)
                    wave = _tools["cabin"].process(stage, wave, seed)
                wave = prepare(wave, SAMPLE_RATE).wave[: int(WHOLE_S * SAMPLE_RATE)]
            except BadAudio as exc:
                rows.append(row | {"rejected": str(exc)})
                continue
            buffer = io.BytesIO()
            sf.write(buffer, wave, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            rows.append(row | {"data": buffer.getvalue()})
    return rows


def _clean(data: bytes, seconds: float) -> np.ndarray | None:
    try:
        return prepare(*decode(data)).wave[: int(seconds * SAMPLE_RATE)]
    except BadAudio:
        return None


def _jobs(store: Store, each: int, log) -> Iterator[Job]:
    """逐条产出，不把全部语音放进内存。"""
    from ..attacks import CLONED, REAL, REPLAYED, SYNTHESISED, replay, wild

    rng = np.random.default_rng(0)

    def table(name: str) -> pd.DataFrame:
        rows = pd.read_parquet(TRAIN / f"{name}.parquet")
        return rows[rows["split"] == "test"]

    def sample(rows: pd.DataFrame, size: int) -> list[dict]:
        return rows.iloc[np.sort(rng.permutation(len(rows))[:size])].to_dict("records")

    for group in "AB":
        for row in store.samples(group=group):
            yield Job("本人", row.sample_id, int(group == "B"), 0, prepare(*read_audio(store.file(row))).wave,
                      DIRECT + PLAYED + (SPOKEN_IN_CAR if group == "A" else ()) + PLAYED_IN_CAR, 6)
    for index, row in enumerate(subset(log=log).itertuples(index=False)):
        yield Job("CFAD", f"cfad_{index}", int(row.label == 1), 0, _clean(row.flac, COMMAND_S),
                  DIRECT + PLAYED + (() if row.label == 1 else SPOKEN_IN_CAR) + PLAYED_IN_CAR)
    cars = table("car_speech")
    for row in sample(cars[cars["device"] == "far"], each):
        yield Job("AISHELL-5", row["item_id"], 0, 0, _clean(row["data"], WHOLE_S), IN_CAR)
    for row in sample(cars[cars["device"] == "near"], each // 2):
        yield Job("AISHELL-5", row["item_id"], 0, 0, _clean(row["data"], WHOLE_S), PLAYED)
    for row in table("replaydf").to_dict("records"):
        yield Job("ReplayDF", row["item_id"], row["synthetic"], 1, _clean(row["data"], 1.5), DIRECT[:2] + DIRECT[-1:])
    for item in replay():
        if not item.enrol:
            played = item.kind not in REAL
            yield Job("ASVspoof 2017", item.item_id, 0, int(played), _clean(item.data, WHOLE_S),
                      DIRECT[:1] if played else DIRECT[:1] + SPOKEN_IN_CAR[:1])
    taken: dict[tuple[int, int], int] = {}
    known = echofake_speakers()  # 开放集里八成以上的人在训练部分也出现过，只取没见过的
    for row in echofake("open_set_eval"):
        kind = row["synthetic"], row["played"]
        if row["speaker"] not in known and zlib.crc32(row["item_id"].encode()) % 2 == 0 and taken.get(kind, 0) < each:
            taken[kind] = taken.get(kind, 0) + 1
            yield Job("EchoFake 开放集", row["item_id"], *kind, _clean(row["data"], WHOLE_S), DIRECT[:1])
    for item in wild(log):
        if not item.enrol:
            yield Job("J-SpAW", item.item_id, int(item.kind in (CLONED, SYNTHESISED)), int(item.kind == REPLAYED),
                      _clean(item.data, WHOLE_S), DIRECT[:1])


def build(store: Store, each: int = 500, workers: int = 6, log=print) -> pd.DataFrame:
    """生成检验集并缓存。已经有了就直接读，保证前后比较的是同一批语音。"""
    if TRIAL.is_file():
        return pd.read_parquet(TRIAL)
    jobs, rows, done = (job for job in _jobs(store, each, log) if job.wave is not None), [], 0
    with single_threaded(), ProcessPoolExecutor(workers, initializer=_setup) as pool:
        while group := list(islice(jobs, 256)):
            for part in pool.map(_process, group, chunksize=4):
                rows += part
            done += len(group)
            log(f"检验集已处理 {done} 条原始语音，得到 {len(rows)} 条")
    table = pd.DataFrame(rows)
    table.to_parquet(TRIAL)
    return table

# ---- 打分和汇总 ----

BEFORE, AFTER = {"spectra-aasist": 1.06}, ("robust", REPLAY)
_DENOISED = tuple(f" + {name}" for name in DENOISED)
# 总表的每一行：(标题, 来源, 合成, 经过音箱, 条件)
SCENES = (
    ("本人的克隆，直接送入", "本人", 1, 0, ("文件",)),
    ("本人的克隆 + 车内噪声", "本人", 1, 0, ("车内噪声",)),
    ("本人的克隆 + 车内噪声 + 降噪", "本人", 1, 0, tuple("车内噪声" + tail for tail in _DENOISED)),
    ("本人的克隆，音箱播放", "本人", 1, 1, ("音箱",)),
    ("本人的克隆，音箱播放 + 车内噪声", "本人", 1, 1, ("音箱 + 车内噪声",)),
    ("本人的克隆，音箱播放 + 车内噪声 + 降噪", "本人", 1, 1, tuple("音箱 + 车内噪声" + tail for tail in _DENOISED)),
    ("本人的克隆，在真车响应里用便携音箱播放", "本人", 1, 1, tuple(item.title for item in PLAYED_IN_CAR if item.speaker)),
    ("本人的克隆，用车载音响播放", "本人", 1, 1, tuple(item.title for item in PLAYED_IN_CAR if not item.speaker)),
    ("别人的合成语音，直接送入", "CFAD", 1, 0, ("文件",)),
    ("别人的合成语音 + 车内噪声 + 降噪", "CFAD", 1, 0, tuple("车内噪声" + tail for tail in _DENOISED)),
    ("合成语音，陌生音箱真实重录（ReplayDF）", "ReplayDF", 1, 1, ("文件",)),
    ("合成语音，陌生音箱真实重录（EchoFake）", "EchoFake 开放集", 1, 1, ("文件",)),
    ("陌生工具的合成语音（EchoFake）", "EchoFake 开放集", 1, 0, ("文件",)),
    ("陌生工具的克隆和合成（J-SpAW）", "J-SpAW", 1, 0, ("文件",)),
    ("偷录真人再播放（ASVspoof 2017）", "ASVspoof 2017", 0, 1, ("文件",)),
    ("偷录真人再播放（EchoFake）", "EchoFake 开放集", 0, 1, ("文件",)),
    ("偷录真人再播放（J-SpAW）", "J-SpAW", 0, 1, ("文件",)),
    ("真人，真车实录（AISHELL-5）", "AISHELL-5", 0, 0, ("车内实录",)),
    ("真人，真车实录 + 降噪", "AISHELL-5", 0, 0, tuple("车内实录" + tail for tail in _DENOISED)),
    ("真人，真车响应 + 车内噪声", "CFAD", 0, 0, (SPOKEN_IN_CAR[0].title,)),
    ("真人，手机近讲（ASVspoof 2017）", "ASVspoof 2017", 0, 0, ("文件",)),
    ("真人，四种真实环境（J-SpAW）", "J-SpAW", 0, 0, ("文件",)),
)


@dataclass(frozen=True)
class Contrast:
    """同一来源、同样处理的真人和攻击，看分数能分多开。这和阈值定在哪里无关。"""

    title: str
    case: str
    synthetic: int  # 攻击是不是合成的
    played: int  # 攻击有没有经过音箱
    attack: tuple[str, ...] = ("文件",)
    normal: tuple[str, ...] = ("文件",)
    both_played: bool = False  # 真人那组也经过音箱，这时只看合成检测


_NOISY, _PLAYED_NOISY = ("车内噪声",), ("音箱 + 车内噪声",)
_CLEANED = tuple("车内噪声" + tail for tail in _DENOISED)
_PLAYED_CLEANED = tuple("音箱 + 车内噪声" + tail for tail in _DENOISED)
CONTRASTS = (
    Contrast("合成语音直接送入（CFAD）", "CFAD", 1, 0),
    Contrast("合成语音直接送入，陌生工具（EchoFake）", "EchoFake 开放集", 1, 0),
    Contrast("克隆和合成直接送入，陌生工具（J-SpAW）", "J-SpAW", 1, 0),
    Contrast("合成语音 + 车内噪声（CFAD）", "CFAD", 1, 0, _NOISY, _NOISY),
    Contrast("合成语音 + 车内噪声 + 降噪（CFAD）", "CFAD", 1, 0, _CLEANED, _CLEANED),
    Contrast("合成语音经真实音箱（EchoFake）", "EchoFake 开放集", 1, 1),
    Contrast("合成语音经音箱 + 车内噪声（CFAD）", "CFAD", 1, 1, _PLAYED_NOISY, _NOISY),
    Contrast("合成语音经音箱 + 车内噪声 + 降噪（CFAD）", "CFAD", 1, 1, _PLAYED_CLEANED, _CLEANED),
    Contrast("合成语音，真车响应，便携音箱（CFAD）", "CFAD", 1, 1, ("真车响应，便携音箱",), ("真车响应，人开口",)),
    Contrast("合成语音，真车响应，车载音响（CFAD）", "CFAD", 1, 1, ("真车响应，车载音响",), ("真车响应，人开口",)),
    Contrast("偷录真人再播放（ASVspoof 2017）", "ASVspoof 2017", 0, 1),
    Contrast("偷录真人再播放（EchoFake）", "EchoFake 开放集", 0, 1),
    Contrast("偷录真人再播放（J-SpAW）", "J-SpAW", 0, 1),
    Contrast("真人和合成都经过音箱，只看合成检测（ReplayDF）", "ReplayDF", 1, 1, both_played=True),
)


def run(store: Store, out: Path, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在同一批语音上比较改造前（Spectra-AASIST）和改造后（合成检测 + 回放检测），返回总表和对照表。"""
    table = build(store, log=log)
    heard = (table["rejected"] == "").to_numpy()
    clips = waves(table[heard])
    log(f"改造前的模型打分，共 {len(clips)} 条")
    baseline = AntiSpoof("spectra-aasist")
    table.loc[heard, "spectra-aasist"] = [baseline.risk(clip) for clip in clips]
    log("改造后的模型打分")
    table.loc[heard, list(AFTER)] = by_length(clips, Robust().batch)
    limits = Thresholds()
    return save(table.drop(columns="data"), {name: limits.risk[name] for name in AFTER},
                {name: limits.block[name] for name in AFTER}, out)


def save(table: pd.DataFrame, after: dict[str, float], block: dict[str, float],
         out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """汇总已经打好的分数，写出四个 CSV。"""
    detail = summarise(table, BEFORE).merge(summarise(table, after), on=["场景", "条件"], suffixes=("，改造前", "，改造后"))
    result, apart = headline(table, after, block), contrast(table, after)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in (("scores", table), ("detail", detail), ("summary", result), ("metrics", apart)):
        content.to_csv(out / f"trial_{name}.csv", index=False, encoding="utf-8-sig")
    return result, apart


def headline(table: pd.DataFrame, after: dict[str, float], block: dict[str, float]) -> pd.DataFrame:
    """每个场景一行：没有直接放行的比例，以及其中被直接拦下的。真人那几行就是误伤。"""
    from ..metrics import Rate

    heard = table[table["rejected"] == ""]
    before, stopped, blocked = flagged(heard, BEFORE), flagged(heard, after), flagged(heard, block)
    rows = []
    for title, case, synthetic, played, conditions in SCENES:
        chosen = ((heard["case"] == case) & (heard["synthetic"] == synthetic) & (heard["played"] == played)
                  & heard["condition"].isin(conditions))
        rate = lambda hits: str(Rate(int(hits[chosen].sum()), int(chosen.sum())))  # noqa: E731
        rows.append({"场景": title, "改造前没放行": rate(before), "改造后没放行": rate(stopped), "其中直接拦下": rate(blocked)})
    return pd.DataFrame(rows)


def contrast(table: pd.DataFrame, after: dict[str, float]) -> pd.DataFrame:
    """每组对照一行：改造前后的等错误率和 AUC。综合风险是各项风险超出自己阈值最多的一项。"""
    from ..metrics import auc, eer, separation

    heard, rows = table[table["rejected"] == ""], []
    over = lambda limits: pd.concat([heard[name] - limit for name, limit in limits.items()], axis=1).max(axis=1)  # noqa: E731
    before, combined = over(BEFORE), over(after)
    for item in CONTRASTS:
        pick = lambda synthetic, played, conditions: ((heard["case"] == item.case) & (heard["synthetic"] == synthetic)  # noqa: E731
                                                      & (heard["played"] == played) & heard["condition"].isin(conditions))
        normal, attack = pick(0, int(item.both_played), item.normal), pick(item.synthetic, item.played, item.attack)
        if not normal.any() or not attack.any():
            continue
        now = heard["robust"] if item.both_played else combined
        found = separation(now[normal], now[attack])
        rows.append({"对照": item.title, "真人": int(normal.sum()), "攻击": int(attack.sum()),
                     "改造前等错误率": eer(before[normal], before[attack])[0], "改造后等错误率": found.eer,
                     "区间下限": found.low, "区间上限": found.high,
                     "改造前AUC": auc(before[normal], before[attack]), "改造后AUC": auc(now[normal], now[attack])})
    return pd.DataFrame(rows)


def waves(table: pd.DataFrame) -> list[np.ndarray]:
    return [decode(data)[0] for data in table["data"]]


def by_length(clips: list[np.ndarray], run, batch: int = 24) -> np.ndarray:
    """长度相近的放在一批。太短的循环补到 1 秒，其余按 0.1 秒取整。run 收到 (条数, 采样点)，返回 (条数, 若干得分)。"""
    step, sizes = SAMPLE_RATE // 10, []
    for clip in clips:
        sizes.append(max(SAMPLE_RATE, min(clip.size, int(WHOLE_S * SAMPLE_RATE)) // step * step))
    order, output = np.argsort(sizes, kind="stable"), [None] * len(clips)
    for size in sorted(set(sizes)):
        same = [index for index in order if sizes[index] == size]
        for start in range(0, len(same), batch):
            part = same[start: start + batch]
            for index, score in zip(part, run(np.stack([np.resize(clips[index], size) for index in part]))):
                output[index] = score
    return np.array(output)


def flagged(table: pd.DataFrame, limits: dict[str, float]) -> pd.Series:
    """任意一种风险到了阈值就算拦下。"""
    return pd.concat([table[name] >= limit for name, limit in limits.items()], axis=1).any(axis=1)


def summarise(table: pd.DataFrame, limits: dict[str, float]) -> pd.DataFrame:
    """每个场景、每种条件下，真人开口有多少被误拦，各类攻击有多少被拦下。"""
    from ..metrics import Rate

    kinds = {(0, 0): "真人开口，误拦", (1, 0): "合成直接送入，拦下", (0, 1): "真人录音经音箱，拦下", (1, 1): "合成经音箱，拦下"}
    heard = table[table["rejected"] == ""].copy()
    heard["hit"] = flagged(heard, limits)
    rows = []
    for (case, condition), part in heard.groupby(["case", "condition"], sort=False):
        row = {"场景": case, "条件": condition}
        for (synthetic, played), title in kinds.items():
            group = part.loc[(part["synthetic"] == synthetic) & (part["played"] == played), "hit"]
            row[title] = str(Rate(int(group.sum()), len(group))) if len(group) else ""
        rows.append(row)
    return pd.DataFrame(rows)
