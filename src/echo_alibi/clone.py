"""调用本机的 GPT-SoVITS 生成 B 组克隆语音。

GPT-SoVITS 在它自己的 conda 环境里运行。权重、配置和中间文件都放在本项目里，不改动它的目录。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr
import yaml

from .audio import read_audio, set_level, to_16k, voiced_span, write_wav
from .config import MODELS, PHRASE, ROOT, SAMPLE_RATE
from .models import CLONING, missing
from .store import REFERENCE, TRIAL, Sample, Store

GSV_HOME = Path(os.environ.get("GPT_SOVITS_HOME", ROOT.parent / "GPT-SoVITS"))
GSV_PYTHON = Path(os.environ.get("GPT_SOVITS_PYTHON", Path.home() / "miniconda3/envs/GPTSoVits/python.exe"))
WEIGHTS = MODELS / "gpt-sovits"
WORKER = ROOT / "scripts" / "gsv_worker.py"
EXTRA = WEIGHTS / "python"  # GPT-SoVITS 环境里缺的包装在这里，不改它的环境
EXTRA_PACKAGES = ("onnxruntime==1.23.2",)
MIN_REFERENCE_S, MAX_REFERENCE_S = 3.1, 10.0  # GPT-SoVITS 要求参考音频在 3–10 秒之间


class CloneError(RuntimeError):
    """克隆失败，消息直接给用户看。"""


@dataclass(frozen=True)
class _Clip:
    """切掉首尾静音的一段参考录音。"""

    sample: Sample
    wave: np.ndarray
    rate: int

    @property
    def seconds(self) -> float:
        return self.wave.size / self.rate


def _trim(store: Store, sample: Sample) -> _Clip:
    wave, rate = read_audio(store.file(sample))
    start, end = voiced_span(to_16k(wave, rate))
    margin, ratio = int(0.1 * SAMPLE_RATE), rate / SAMPLE_RATE
    clip = _Clip(sample, wave[int(max(0, start - margin) * ratio): int((end + margin) * ratio)], rate)
    if clip.seconds > MAX_REFERENCE_S:
        raise CloneError(f"克隆参考 {sample.sample_id} 有 {clip.seconds:.1f} 秒，最长 10 秒，请重录")
    return clip


def _length(pack: list[_Clip]) -> float:
    return sum(clip.seconds for clip in pack)


def _packs(clips: list[_Clip]) -> list[list[_Clip]]:
    """够长的录音各自做参考。都不够长时，把同一个人的几条拼起来；还不够才重复。"""
    long = [[clip] for clip in clips if clip.seconds >= MIN_REFERENCE_S]
    if long:
        return long
    result: list[list[_Clip]] = []
    for speaker in dict.fromkeys(clip.sample.speaker for clip in clips):
        packs: list[list[_Clip]] = [[]]
        for clip in (item for item in clips if item.sample.speaker == speaker):
            if _length([*packs[-1], clip]) > MAX_REFERENCE_S:
                packs.append([])
            packs[-1].append(clip)
        enough = [pack for pack in packs if _length(pack) >= MIN_REFERENCE_S]
        result += enough or [packs[0] * math.ceil(MIN_REFERENCE_S / _length(packs[0]))]
    return result


def _reference(pack: list[_Clip], folder: Path) -> dict:
    """把一组录音存成一个参考文件。编号里能看出用了哪几条，重复的会出现多次。"""
    rate, name = pack[0].rate, "+".join(clip.sample.sample_id for clip in pack)
    parts = [clip.wave if clip.rate == rate else soxr.resample(clip.wave, clip.rate, rate) for clip in pack]
    path = folder / f"{name}.wav"
    write_wav(path, np.concatenate([set_level(part, -23.0) for part in parts]), rate)
    return {"id": name, "speaker": pack[0].sample.speaker, "audio": str(path),
            "text": "".join(clip.sample.text.rstrip("。") + "。" for clip in pack)}


def _tasks(phrases: Sequence[str], count: int, references: list[dict]) -> list[dict]:
    """每一轮把所有口令各说一遍，同一轮用同一条参考，避免某句口令总是配某条参考。"""
    return [{"text": phrase, "reference": references[turn % len(references)]}
            for turn in range(count) for phrase in phrases]


def install_extra(log=print) -> None:
    """给 GPT-SoVITS 的 Python 补上缺的包，装在本项目目录里。"""
    if EXTRA.is_dir():
        return
    log("安装 GPT-SoVITS 缺少的包：" + "、".join(EXTRA_PACKAGES))
    subprocess.run([str(GSV_PYTHON), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "--no-deps", "--target", str(EXTRA), *EXTRA_PACKAGES], check=True)


def _check() -> None:
    lost = missing(CLONING)
    if lost or not EXTRA.is_dir():
        name = lost[0].local if lost else "onnxruntime"
        raise CloneError(f"缺少克隆需要的 {name}，请运行 echo-alibi fetch --cloning")
    for path, name in ((GSV_HOME / "GPT_SoVITS", "GPT-SoVITS 目录"), (GSV_PYTHON, "GPT-SoVITS 的 Python")):
        if not path.exists():
            raise CloneError(f"找不到{name}：{path}")


def _config(folder: Path) -> Path:
    pretrained = GSV_HOME / "GPT_SoVITS" / "pretrained_models"
    path = folder / "tts_infer.yaml"
    path.write_text(yaml.safe_dump({"custom": {
        "version": "v2ProPlus", "device": "cuda", "is_half": True,
        "t2s_weights_path": str(WEIGHTS / "s1v3.ckpt"),
        "vits_weights_path": str(WEIGHTS / "v2Pro" / "s2Gv2ProPlus.pth"),
        "bert_base_path": str(pretrained / "chinese-roberta-wwm-ext-large"),
        "cnhuhbert_base_path": str(pretrained / "chinese-hubert-base"),
    }}, allow_unicode=True), encoding="utf-8")
    return path


def synthesise(tasks: list[dict], folder: Path, first_seed: int, log=print) -> Iterator[tuple[int, Path, int]]:
    """在 GPT-SoVITS 的环境里逐条合成，产出 (任务序号, 音频路径, 随机种子)。中途停止会结束子进程。"""
    _check()
    job_file = folder / "job.json"
    job_file.write_text(json.dumps({
        "home": str(GSV_HOME), "weights": str(WEIGHTS), "extra": str(EXTRA), "config": str(_config(folder)),
        "tasks": tasks, "first_seed": first_seed, "output": str(folder / "out"),
    }, ensure_ascii=False), encoding="utf-8")
    process = subprocess.Popen(
        [str(GSV_PYTHON), str(WORKER), str(job_file)], cwd=GSV_HOME, text=True, encoding="utf-8",
        errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=os.environ | {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    tail: list[str] = []
    done = 0
    try:
        for line in process.stdout:
            line = line.rstrip()
            tail = [*tail[-29:], line]
            if not line.startswith("@@"):
                continue
            event = json.loads(line[2:])
            if "note" in event:
                log(event["note"])
                continue
            done += 1
            yield event["task"], Path(event["path"]), event["seed"]
    finally:
        if process.poll() is None and done < len(tasks):
            process.kill()
        process.wait()
    if done < len(tasks):
        raise CloneError(f"只生成了 {done}/{len(tasks)} 条。GPT-SoVITS 最后的输出：\n" + "\n".join(tail[-12:]))


def clone(store: Store, count: int, phrases: Sequence[str] = (PHRASE,), progress=None, log=print,
          replace: bool = False) -> list[Sample]:
    """每句口令生成 count 条，写入 B 组。只能用本人授权的声音。

    replace 为真时，生成成功后把这几句原来的 B 和它们的重录移到回收站。
    """
    _check()
    clips = [_trim(store, row) for row in store.samples(REFERENCE)]
    if not clips:
        raise CloneError("先录克隆参考，一条 5–9 秒的，或者几条短的")
    existing = store.samples(group="B")
    old = [row.sample_id for row in existing if row.text in phrases] if replace else []
    made: list[Sample] = []
    with tempfile.TemporaryDirectory(prefix="echo-alibi-") as name:
        folder = Path(name)
        tasks = _tasks(phrases, count, [_reference(pack, folder) for pack in _packs(clips)])
        first_seed = 1000 + max((int(row.pair) for row in existing), default=0) * 10
        for index, path, seed in synthesise(tasks, folder, first_seed, log):
            task = tasks[index]
            made.append(store.add(
                *read_audio(path), TRIAL, "B", task["reference"]["speaker"], text=task["text"],
                capture=f"GPT-SoVITS v2ProPlus；参考={task['reference']['id']}；seed={seed}"))
            if progress:
                progress(len(made), len(tasks), f"{made[-1].sample_id} {task['text']}")
    if old:
        store.remove(*old)
    return made
