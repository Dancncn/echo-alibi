"""用公开的真实录音和实测设备检验拦截方案。全程不出声。

own        本人的真声和克隆，经过 ReplayDF 实测的真实音箱和麦克风
rerecorded 别人的真人和合成语音，用真实音箱重录（ReplayDF）
replay     偷录真人说话再播放，走完声纹和防伪两关（ASVspoof 2017 V2）
car        车内麦克风阵列录的真人、真人回放和合成回放（ReMASC，要登录 IEEE DataPort 取得下载链接）
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import io
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
from scipy.signal import butter, sosfilt

from .audio import TARGET_DBFS, BadAudio, prepare, read_audio, set_level, to_16k
from .cfad import COMMAND_S
from .channel import Chain, play_through
from .config import MODELS, SAMPLE_RATE
from .judge import PRIMARY, Judge, Thresholds
from .metrics import Rate, separation
from .scorers import ANTI_SPOOF, NAMES, AntiSpoof, SpeakerEncoder, voiceprint
from .store import Store

PUBLIC = MODELS / "public"
LIVE, PARKED, DRIVING = "真人说话", "真人说话，停车", "真人说话，行驶"
REPLAYED, CAR_AUDIO, PORTABLE = "真人录音回放", "真人录音回放，车载音响", "真人录音回放，便携设备"
TTS_REPLAYED = "合成语音回放"
REAL_AGAIN, FAKE_AGAIN = "真人，音箱重录", "合成，音箱重录"
OWN_REAL, OWN_CLONE = "本人真声，经实测音箱", "本人克隆，经实测音箱"
REAL = frozenset({LIVE, PARKED, DRIVING, REAL_AGAIN, OWN_REAL})

_AGENT = {"User-Agent": "echo-alibi (https://github.com/Dancncn/echo-alibi)"}
_DATASHARE = "https://datashare.ed.ac.uk/server/api/core/bitstreams/{}/content"
_ASVSPOOF = {
    "ASVspoof2017_V2_dev.zip": ("4daef0d3-f9e8-49e4-9ffc-a7362842a8f2", "578d3c4d2782eb033aef63af09227cce"),
    "protocol_V2.zip": ("dbf267c4-517e-4193-9cdf-c8eadc82ec78", "303fb350845383350770e5b1a1fcb8d4"),
}
_REPLAYDF = ("mueller91/ReplayDF", "7e9b4124410455ec7837d69ded6fc8e8eda95292")
_CAR_HIGHPASS = butter(2, 100, btype="highpass", fs=SAMPLE_RATE, output="sos")
CAR_CACHE = PUBLIC / "remasc_car.parquet"
ENROLL_CLIPS = 5


@dataclass(frozen=True)
class Item:
    item_id: str
    kind: str
    speaker: str
    detail: str
    data: bytes
    enrol: bool = False  # 只用来注册声纹，不参与测试


# ---- 读取网上的文件 ----

def _open(url: str, headers: dict | None = None) -> tuple[bytes, http.client.HTTPMessage]:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=_AGENT | (headers or {})), timeout=120) as reply:
                return reply.read() if not headers or reply.status == 206 else b"", reply.headers
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise RuntimeError("链接打不开，可能已经过期，请重新复制一次") from exc
            problem = exc
        except (OSError, http.client.HTTPException) as exc:
            problem = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"下载失败，请检查网络：{problem}")


def _part(url: str, start: int, end: int) -> tuple[bytes, int]:
    """读取网上文件的 [start, end)，返回 (内容, 文件总长)。"""
    data, headers = _open(url, {"Range": f"bytes={start}-{end - 1}"})
    total = headers.get("Content-Range", "").rpartition("/")[2]
    if not total.isdigit():
        raise RuntimeError("这个链接不支持分段读取，请下载完整的 zip，再传入文件路径")
    return data, int(total)


class _RemoteFile(io.RawIOBase):
    """让 zipfile 读取网上 zip 的目录。"""

    def __init__(self, url: str) -> None:
        self.url, self.position, self.size = url, 0, _part(url, 0, 1)[1]

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.size, self.position + size)
        data = _part(self.url, self.position, end)[0] if end > self.position else b""
        self.position += len(data)
        return data


class Archive:
    """本地或网上的 zip。网上的只读目录和用到的文件，不下载整包。"""

    def __init__(self, source: str | Path) -> None:
        self.url = str(source) if str(source).startswith(("http://", "https://")) else ""
        self.zip = zipfile.ZipFile(_RemoteFile(self.url) if self.url else source)
        self.wavs = {Path(name).stem: name for name in self.zip.namelist() if name.lower().endswith(".wav")}

    def read(self, name: str) -> bytes:
        if not self.url:
            return self.zip.read(name)
        info = self.zip.getinfo(name)
        raw, _ = _part(self.url, info.header_offset, info.header_offset + info.compress_size + 4096)
        start = 30 + sum(struct.unpack("<HH", raw[26:30]))  # 文件头的长度不固定，写在头里
        data = raw[start: start + info.compress_size]
        if info.compress_type != zipfile.ZIP_STORED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != info.CRC:
            raise RuntimeError(f"{name} 下载不完整，请重试")
        return data


# ---- 数据集 ----

def replay() -> list[Item]:
    """ASVspoof 2017 V2 开发集：真人短句，以及用真实设备播放再录的版本。首次下载约 140 MB。"""
    for name, (bitstream, md5) in _ASVSPOOF.items():
        if not (PUBLIC / name).is_file():
            data, _ = _open(_DATASHARE.format(bitstream))
            if hashlib.md5(data).hexdigest() != md5:
                raise RuntimeError(f"{name} 下载不完整，请重试")
            PUBLIC.mkdir(parents=True, exist_ok=True)
            (PUBLIC / name).write_bytes(data)
    with zipfile.ZipFile(PUBLIC / "protocol_V2.zip") as archive:
        listing = next(name for name in archive.namelist() if name.endswith("V2_dev.trl.txt"))
        lines = [line.split() for line in archive.read(listing).decode().splitlines() if line.strip()]
    archive, enrolled, items = Archive(PUBLIC / "ASVspoof2017_V2_dev.zip"), {}, []
    for name, label, speaker, phrase, environment, playback, recorder in lines:
        phrases = enrolled.setdefault(speaker, set())
        genuine = label == "genuine"
        enrol = genuine and phrase not in phrases and len(phrases) < ENROLL_CLIPS  # 每人用 5 句不同的话注册
        if enrol:
            phrases.add(phrase)
        items.append(Item(Path(name).stem, LIVE if genuine else REPLAYED, speaker,
                          phrase if genuine else f"{environment}/{playback}/{recorder}",
                          archive.read(archive.wavs[Path(name).stem]), enrol))
    return items


def _hub_files() -> list[str]:
    from huggingface_hub import HfApi

    return sorted(HfApi().list_repo_files(_REPLAYDF[0], repo_type="dataset", revision=_REPLAYDF[1]))


def _hub_wave(name: str) -> tuple[np.ndarray, int]:
    from huggingface_hub import hf_hub_url

    data, _ = _open(hf_hub_url(_REPLAYDF[0], name, repo_type="dataset", revision=_REPLAYDF[1]))
    return _decode(data)


def _decode(data: bytes) -> tuple[np.ndarray, int]:
    """多声道录音只取第一个麦克风，不做波束形成。"""
    wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return wave[:, 0], rate


def _flac(wave: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, wave, SAMPLE_RATE, format="FLAC", subtype="PCM_24")
    return buffer.getvalue()


def _load_items(cache: Path) -> list[Item]:
    return [Item(**row) for row in pd.read_parquet(cache).to_dict("records")]


def _save_items(cache: Path, items: list[Item]) -> list[Item]:
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(item) for item in items]).to_parquet(cache)
    return items


def rerecorded(per_device: int = 3, log=print) -> list[Item]:
    """ReplayDF：每组音箱和麦克风各取几条真人和合成。首次下载约 650 个文件，结果缓存在本地。"""
    cache = PUBLIC / f"replaydf_{per_device}.parquet"
    if cache.is_file():
        return _load_items(cache)
    pools: dict[tuple[str, str], list[str]] = {}
    for name in _hub_files():
        parts = name.split("/")
        if parts[0] == "wav" and name.endswith(".wav"):
            pools.setdefault((parts[1], parts[2]), []).append(name)
    rng = np.random.default_rng(0)
    chosen = [(device, label, str(name)) for (device, label), pool in sorted(pools.items())
              for name in rng.choice(pool, min(per_device, len(pool)), replace=False)]
    log(f"下载 ReplayDF 的 {len(chosen)} 条录音")

    def load(entry: tuple[str, str, str]) -> Item:
        device, label, name = entry
        return Item(Path(name).stem, FAKE_AGAIN if label == "spoof" else REAL_AGAIN, "",
                    f"{device}/{name.split('/')[-2]}", _flac(to_16k(*_hub_wave(name))))

    with ThreadPoolExecutor(8) as pool:
        return _save_items(cache, list(pool.map(load, chosen)))


def measured_chains(log=print) -> list[Chain]:
    """ReplayDF 实测的音箱和麦克风响应。剔除测量质量差的；信噪比取自同一组设备的真实重录。"""
    cache = PUBLIC / "replaydf_chains.npz"
    if not cache.is_file():
        log("下载 ReplayDF 的实测响应")
        names = [name for name in _hub_files() if name.endswith("/RIR.wav")]
        with ThreadPoolExecutor(8) as pool:
            waves = list(pool.map(_hub_wave, names))
        kept = {name.split("/")[1]: response for name, (wave, rate) in zip(names, waves)
                if (response := _clean_response(wave, rate)) is not None}
        levels: dict[str, list[float]] = {}
        for item in rerecorded(log=log):
            try:
                level = prepare(*_decode(item.data)).snr_db
            except BadAudio:
                continue
            if level is not None:
                levels.setdefault(item.detail.split("/")[0], []).append(level)
        typical = float(np.median([np.median(values) for values in levels.values()]))
        np.savez_compressed(cache, names=list(kept), responses=np.stack(list(kept.values())),
                            snr_db=[np.median(levels.get(name, [typical])) for name in kept])
    data = np.load(cache)
    return [Chain(str(name), response, float(snr))
            for name, response, snr in zip(data["names"], data["responses"], data["snr_db"])]


def _clean_response(wave: np.ndarray, rate: int) -> np.ndarray | None:
    """截取直达声前 5 毫秒到后 0.5 秒。能量太分散、或混响比直达声还强的，说明没测准，返回 None。"""
    peak = int(np.argmax(np.abs(wave)))
    main = wave[max(0, peak - int(0.005 * rate)): peak + int(0.5 * rate)].astype(np.float64)
    early, late = (np.sum(part**2) for part in np.split(main, [int(0.055 * rate)]))
    if np.sum(main**2) < 0.8 * np.sum(wave.astype(np.float64) ** 2) or early < 10**0.5 * late:
        return None
    response = soxr.resample(main, rate, SAMPLE_RATE, quality="VHQ")[: int(0.5 * SAMPLE_RATE)]
    return (response / np.abs(response).max()).astype(np.float32)


def car(source: str | Path, owners: int = 20, each: int = 8) -> list[Item]:
    """ReMASC 车内部分的分层抽样，最多约 900 条。source 是 zip 的路径或下载链接。

    同一个人配同一个麦克风阵列算一位车主：用 5 条停车时的真声注册，其余用来测试。
    """
    archive, pools = Archive(source), {}
    for row in _remasc_rows(archive):
        item_id, speech, speaker, place, position, origin, playback, recorder = row[:8]
        if place != "4" or speech not in ("2", "3"):
            continue
        if speech == "2":
            kind = PARKED if position.startswith("1") else DRIVING
        else:
            kind = TTS_REPLAYED if origin == "3" else CAR_AUDIO if playback == "5" else PORTABLE
        pools.setdefault((speaker, recorder), {}).setdefault(kind, []).append(item_id)

    rng, picks = np.random.default_rng(0), []
    people = [owner for owner in sorted(pools) if owner[0] != "0"]  # 0 是合成语音，没有本人
    people = [people[index] for index in rng.permutation(len(people))]
    people.sort(key=lambda owner: len(pools[owner].get(PARKED, [])) <= ENROLL_CLIPS)  # 够注册的优先
    for owner in people[:owners]:
        pool = {kind: rng.permutation(ids).tolist() for kind, ids in pools[owner].items()}
        parked = pool.get(PARKED, [])
        if len(parked) > ENROLL_CLIPS:
            picks += [(item_id, PARKED, owner, True) for item_id in parked[:ENROLL_CLIPS]]
            pool[PARKED] = parked[ENROLL_CLIPS:]
        picks += [(item_id, kind, owner, False) for kind in (PARKED, DRIVING, CAR_AUDIO, PORTABLE)
                  for item_id in pool.get(kind, [])[:each]]
    generic = [(item_id, owner) for owner, pool in sorted(pools.items()) for item_id in pool.get(TTS_REPLAYED, [])]
    picks += [(generic[index][0], TTS_REPLAYED, ("", generic[index][1][1]), False)
              for index in rng.permutation(len(generic))[: owners * each]]

    def load(pick: tuple[str, str, tuple[str, str], bool]) -> Item:
        item_id, kind, (speaker, recorder), enrol = pick
        wave = sosfilt(_CAR_HIGHPASS, to_16k(*_decode(archive.read(archive.wavs[item_id]))))  # 车机都会先滤掉低频轰鸣
        return Item(item_id, kind, f"{speaker}@{recorder}" if speaker else "", f"阵列{recorder}", _flac(wave), enrol)

    with ThreadPoolExecutor(8 if archive.url else 1) as pool:
        return list(pool.map(load, picks))


def _remasc_rows(archive: Archive) -> list[list[str]]:
    """各子集的 meta.csv 合在一起，按编号去重。列的含义见数据集自带的 readme。"""
    rows = {}
    for name in archive.zip.namelist():
        if name.endswith("meta.csv"):
            for row in csv.reader(io.StringIO(archive.read(name).decode("utf-8-sig"))):
                if len(row) >= 9 and row[0].strip() in archive.wavs:
                    rows[row[0].strip()] = [cell.strip() for cell in row]
    return [rows[item_id] for item_id in sorted(rows)]


# ---- 打分和汇总 ----

def score(items: list[Item], detectors: dict, encoder=None, seconds: float | None = None, log=print) -> pd.DataFrame:
    """逐条打分，被拒收的也留下记录。有注册录音的说话人会算声纹。seconds 用来截成口令长度。"""
    rows, vectors = [], {}
    for index, item in enumerate(items):
        row = {"item_id": item.item_id, "kind": item.kind, "speaker": item.speaker, "detail": item.detail,
               "enrol": item.enrol, "rejected": "", "similarity": np.nan}
        try:
            wave = prepare(*_decode(item.data)).wave
        except BadAudio as exc:
            rows.append(row | {"rejected": str(exc)})
            continue
        if seconds is not None:
            wave = set_level(wave[: int(seconds * SAMPLE_RATE)], TARGET_DBFS)
        if encoder:
            vectors[index] = encoder.embed(wave)
        if not item.enrol:
            row |= _risks(wave, detectors)
        rows.append(row)
        if (index + 1) % 500 == 0:
            log(f"已打分 {index + 1}/{len(items)}")
    table = pd.DataFrame(rows)
    for _, part in table.groupby("speaker"):
        own = [vectors[index] for index in part.index[part["enrol"]] if index in vectors]
        for index in part.index if own else ():
            if index in vectors:
                table.loc[index, "similarity"] = float(vectors[index] @ voiceprint(own))
    return table[~table["enrol"]].drop(columns="enrol").reset_index(drop=True)


def _risks(wave: np.ndarray, detectors: dict) -> dict[str, float]:
    return {f"risk_{name}": model.risk(wave) for name, model in detectors.items()}


def own_voice(store: Store, detectors: dict, encoder, chains: list[Chain], log=print) -> pd.DataFrame:
    """让本人的每条真声和克隆都经过每一组实测设备，再走完两关。"""
    owner, rows = Judge(store, encoder, detectors).owner_voiceprint(), []
    samples = store.samples(group="A") + store.samples(group="B")
    if owner is None or not samples:
        return pd.DataFrame()
    for number, sample in enumerate(samples):
        wave = prepare(*read_audio(store.file(sample))).wave
        for chain in chains:
            row = {"item_id": sample.sample_id, "kind": OWN_REAL if sample.group == "A" else OWN_CLONE,
                   "speaker": sample.speaker, "detail": chain.name, "rejected": "", "similarity": np.nan}
            try:
                heard = prepare(play_through(chain, wave, zlib.crc32(f"{sample.sample_id}/{chain.name}".encode())),
                                SAMPLE_RATE).wave
            except BadAudio as exc:
                rows.append(row | {"rejected": str(exc)})
                continue
            rows.append(row | {"similarity": float(encoder.embed(heard) @ owner)} | _risks(heard, detectors))
        if (number + 1) % 10 == 0:
            log(f"本人录音 {number + 1}/{len(samples)}")
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame, limits: Thresholds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (每类语音的通过情况, 各模型能否把真人和攻击分开)。拒收的单独计数，不进分母。"""
    kinds = sorted(dict.fromkeys(table["kind"]), key=lambda kind: kind not in REAL)
    gates, apart = [], []
    for kind in kinds:
        everything = table[table["kind"] == kind]
        part = everything[everything["rejected"] == ""]
        flagged = part[f"risk_{PRIMARY}"] >= limits.risk[PRIMARY]
        like = part["similarity"] >= limits.speaker
        known = part["similarity"].notna().any()
        gates.append({
            "语音": kind, "条数": len(part), "拒收": len(everything) - len(part),
            "通过声纹": str(Rate(int(like.sum()), len(part))) if known else "不适用",
            "防伪拦下": str(Rate(int(flagged.sum()), len(part))),
            "两关后放行": str(Rate(int((like & ~flagged).sum()), len(part))) if known else "不适用",
        })
    tested = table[table["rejected"] == ""]
    for kind in (kind for kind in kinds if kind not in REAL):
        for name in ANTI_SPOOF:
            real = tested.loc[tested["kind"].isin(REAL), f"risk_{name}"]
            attack = tested.loc[tested["kind"] == kind, f"risk_{name}"]
            if min(len(real), len(attack)) == 0:
                continue
            result = separation(real, attack)
            apart.append({"攻击": kind, "模型": NAMES[name], "等错误率": result.eer, "区间下限": result.low,
                          "区间上限": result.high, "误伤": float((real >= limits.risk[name]).mean()),
                          "漏判": float((attack < limits.risk[name]).mean())})
    return pd.DataFrame(gates), pd.DataFrame(apart)


def by_device(table: pd.DataFrame, limits: Thresholds) -> str:
    """不同设备之间差别多大。同一条录音在各设备上的结果不独立，所以按设备看分布。"""
    part = table[(table["kind"] == OWN_CLONE) & (table["rejected"] == "")]
    share = (part[f"risk_{PRIMARY}"] >= limits.risk[PRIMARY]).groupby(part["detail"]).mean()
    low, middle, high = np.percentile(share, [10, 50, 90])
    return (f"{len(share)} 组设备各自拦下克隆的比例：中位 {middle:.0%}，较差的一成不超过 {low:.0%}，"
            f"较好的一成至少 {high:.0%}；达到 90% 的有 {int((share >= 0.9).sum())} 组")


def run(out: Path, store: Store, remasc: str | None = None, log=print) -> None:
    """依次跑各项测试，打印汇总，并把逐条分数写进 out。给了 remasc 就只跑车内测试。"""
    detectors, encoder, limits = {name: AntiSpoof(name) for name in ANTI_SPOOF}, SpeakerEncoder(), Thresholds()
    out.mkdir(parents=True, exist_ok=True)

    def report(name: str, title: str, table: pd.DataFrame) -> None:
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        gates, apart = summarise(table, limits)
        log(f"\n== {title}\n{gates.to_string(index=False)}\n\n"
            f"{apart.to_string(index=False, float_format=lambda value: f'{value:.1%}')}")

    if remasc:
        log("读取 ReMASC 目录并抽样")
        _save_items(CAR_CACHE, car(remasc))
    if CAR_CACHE.is_file():
        report("car", "车内麦克风阵列（ReMASC）", score(_load_items(CAR_CACHE), detectors, encoder, log=log))
    if remasc:
        return
    own = own_voice(store, detectors, encoder, measured_chains(log), log)
    if len(own):
        report("own", "本人的真声和克隆，经过实测音箱和麦克风", own)
        log(by_device(own, limits))
    again = rerecorded(log=log)
    report("rerecorded", "别人的合成语音，用真实音箱重录，整句（ReplayDF）", score(again, detectors, log=log))
    report("rerecorded_short", f"同上，截到 {COMMAND_S} 秒", score(again, detectors, seconds=COMMAND_S, log=log))
    report("replay", "偷录真人说话再播放（ASVspoof 2017 V2）", score(replay(), detectors, encoder, log=log))
