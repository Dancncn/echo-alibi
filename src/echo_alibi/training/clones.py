"""中文克隆语音，以及同一批人的真人对照。

参考音色和真人录音都取自 AISHELL-3（Apache-2.0）：它是专为语音合成公开的多人语料，用来克隆不越权。
克隆念的句子也来自同一份语料，这样真人和克隆的内容、音色都对得上，模型只能去学合成留下的痕迹，
学不到“说口令的就是假的”。本人的声音不在里面。

aishell3  真人录音
clones    用 GPT-SoVITS v2ProPlus 克隆同一批人
"""

from __future__ import annotations

import io
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from ..audio import BadAudio, prepare, read_audio, set_level, to_16k, write_wav
from ..clone import MAX_REFERENCE_S, MIN_REFERENCE_S, synthesise
from ..config import MODELS, SAMPLE_RATE
from .spoof_speech import COLUMNS, TRAIN, _open, _patient, _save, _url

_AISHELL3 = ("AISHELL/AISHELL-3", "f20d5db4a31fe779ef07bb1af4ea92da5c786622")
SYSTEM = "GPT-SoVITS v2ProPlus"
PER_SPEAKER, REFERENCES = 30, 4


def _catalogue() -> pd.DataFrame:
    """能用的录音：剔除 14 岁以下的人，以及 CFAD 测试子集里出现过的人。"""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(_AISHELL3[0], repo_type="dataset", revision=_AISHELL3[1])
    table = pd.DataFrame({"file": [name for name in files if name.endswith(".wav")]})
    table["name"], table["speaker"] = table["file"].str.rsplit("/", n=1).str[-1], table["file"].str.split("/").str[-2]
    read = lambda name: _open(_url(_AISHELL3, name))[0].decode("utf-8").splitlines()  # noqa: E731
    texts = {}
    for part in ("train", "test"):
        for line in read(f"{part}/content.txt"):
            name, _, words = line.partition("\t")
            texts[name] = "".join(words.split()[::2])
    children = {line.split()[0] for line in read("spk-info.txt") if len(line.split()) == 4 and line.split()[1] == "A"}
    tested = pd.read_parquet(MODELS / "reference" / "cfad_subset.parquet", columns=["id"])["id"].str.extract(r"(SSB\d{4})")[0]
    table["text"] = table["name"].map(texts)
    return table[table["text"].notna() & ~table["speaker"].isin(children | set(tested.dropna()))].reset_index(drop=True)


def aishell3(log=print) -> None:
    table = _catalogue().sample(frac=1, random_state=0)
    plan = table[table.groupby("speaker").cumcount() < PER_SPEAKER]
    plan = plan.assign(item_id="aishell3_" + plan["name"].str.removesuffix(".wav"), source="AISHELL-3", lang="zh",
                       synthetic=0, played=0)
    _save("aishell3", plan, lambda name: _open(_url(_AISHELL3, name))[0], log)


def _references(table: pd.DataFrame, folder: Path) -> list[dict]:
    """每人挑几条 3 到 10 秒的录音当参考。"""
    table = table.sample(frac=1, random_state=1)
    table = table[table["text"].str.len().between(12, 36)]
    table = table[table.groupby("speaker").cumcount() < REFERENCES]

    def load(row: dict) -> dict | None:
        wave, rate = sf.read(io.BytesIO(_patient(lambda: _open(_url(_AISHELL3, row["file"]))[0])), dtype="float32")
        if not MIN_REFERENCE_S <= wave.size / rate <= MAX_REFERENCE_S:
            return None
        path = folder / row["name"]
        write_wav(path, set_level(wave, -23.0), rate)
        return {"id": path.stem, "speaker": row["speaker"], "audio": str(path), "text": row["text"] + "。"}

    with ThreadPoolExecutor(8) as pool:
        return [item for item in pool.map(load, table.to_dict("records")) if item]


def _clone(count: int, seed: int, log) -> pd.DataFrame:
    """轮流克隆每个人，句子随机，长度以短句为主，接近口令。"""
    table, rng = _catalogue(), np.random.default_rng(seed)
    short = table["text"][table["text"].str.len().between(4, 9)].unique()
    longer = table["text"][table["text"].str.len().between(10, 18)].unique()
    with tempfile.TemporaryDirectory(prefix="echo-alibi-", ignore_cleanup_errors=True) as name:
        folder, rows = Path(name), []
        references = _references(table, folder)
        log(f"{len({item['speaker'] for item in references})} 个人，{len(references)} 条参考，开始生成 {count} 条")
        tasks = [{"text": str(rng.choice(short if rng.random() < 0.7 else longer)), "reference": references[turn % len(references)]}
                 for turn in range(count)]
        for index, path, voice_seed in synthesise(tasks, folder, 500_000 * (seed + 1), log):
            wave, buffer = to_16k(*read_audio(path)), io.BytesIO()
            path.unlink()
            try:
                prepare(wave, SAMPLE_RATE)
            except BadAudio:
                continue
            sf.write(buffer, wave[: 6 * SAMPLE_RATE], SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            reference = tasks[index]["reference"]
            rows.append({"item_id": f"clone_{reference['id']}_{voice_seed}", "source": "GPT-SoVITS", "speaker": reference["speaker"],
                         "device": "", "system": SYSTEM, "synthetic": 1, "played": 0, "lang": "zh", "split": "train",
                         "data": buffer.getvalue()})
            if len(rows) % 100 == 0:
                log(f"已克隆 {len(rows)}/{count}")
    return pd.DataFrame(rows)[COLUMNS].astype({"synthetic": "int8", "played": "int8"})


def clones(sizes: tuple[int, ...] = (3000, 2000), log=print) -> None:
    """单个进程用不满显卡，所以分几份同时生成。"""
    with ThreadPoolExecutor(len(sizes)) as pool:
        tables = list(pool.map(lambda job: _clone(job[1], job[0], log), enumerate(sizes)))
    pd.concat(tables, ignore_index=True).to_parquet(TRAIN / "clones.parquet", index=False)


def build(log=print) -> None:
    """已有的直接复用。克隆需要显卡，并按 docs/technical.md 配好 GPT-SoVITS。"""
    for make in (aishell3, clones):
        if (TRAIN / f"{make.__name__}.parquet").is_file():
            log(f"{make.__name__}.parquet 已存在，直接使用")
        else:
            make(log=log)
