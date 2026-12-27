"""量一次判断要花多久。只算参与判定的部分，不含只作对照的模型。"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .audio import prepare
from .config import SAMPLE_RATE
from .scorers import GATES, SpeakerEncoder, load_detectors

LENGTHS_S = (1.5, 4.0)  # 一句口令；防伪最多听的长度


def _speech_like(seconds: float, seed: int) -> np.ndarray:
    """响度有起伏的噪声，能通过人声检查。模型的耗时只和长度有关，和内容无关。"""
    size = int(seconds * SAMPLE_RATE)
    beats = np.abs(np.sin(2 * np.pi * 4 * np.arange(size) / SAMPLE_RATE)) + 1e-3
    return (np.random.default_rng(seed).normal(0, 0.1, size) * beats).astype(np.float32)


def run(rounds: int = 50, threads: int = 0) -> tuple[pd.DataFrame, str]:
    """返回 (各步骤的耗时，单位毫秒；设备说明)。每种长度取 rounds 次的中位数。"""
    import torch

    if threads:
        torch.set_num_threads(threads)
    started = time.perf_counter()
    encoder, detectors = SpeakerEncoder(), {name: model for name, model in load_detectors().items() if name in GATES}

    def once(wave: np.ndarray) -> list[float]:
        marks = [time.perf_counter()]
        clip = prepare(wave, SAMPLE_RATE).wave
        marks.append(time.perf_counter())
        encoder.embed(clip)
        marks.append(time.perf_counter())
        for model in detectors.values():
            model.risk(clip)
        marks.append(time.perf_counter())
        return [1000 * value for value in (*np.diff(marks), marks[-1] - marks[0])]

    once(_speech_like(LENGTHS_S[0], 0))
    loading = time.perf_counter() - started
    for seconds in LENGTHS_S:
        once(_speech_like(seconds, 0))  # 每种长度的第一次偏慢，不计入
    # 两种长度交替测，显卡升降频对它们的影响才一样。形状是 (次数, 长度, 步骤)
    spent = np.array([[once(_speech_like(seconds, seed)) for seconds in LENGTHS_S] for seed in range(1, rounds + 1)])
    middle, slow = np.median(spent, axis=0), np.percentile(spent[..., -1], 95, axis=0)
    rows = [{"语音长度": f"{seconds} 秒", **dict(zip(("预处理", "声纹", "防伪", "合计"), middle[index])),
             "合计，最慢的 5%": slow[index]} for index, seconds in enumerate(LENGTHS_S)]
    if torch.cuda.is_available():
        device = f"{torch.cuda.get_device_name()}，模型和计算占显存 {torch.cuda.max_memory_reserved() / 2**30:.1f} GB"
    else:
        device = f"处理器，{torch.get_num_threads()} 个线程"
    return pd.DataFrame(rows), f"{device}；启动时加载模型 {loading:.0f} 秒"
