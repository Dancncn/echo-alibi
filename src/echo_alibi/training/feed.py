"""训练数据的生产进程：读语音、模拟采集条件、拼成一批。

这里不加载 torch。Windows 上每个加载 torch 的进程都会预占近 3 GB 内存，8 个就会把整台机器占满。
"""

from __future__ import annotations

import multiprocessing
import threading
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SAMPLE_RATE
from .augment import Scene
from .pools import TRAIN, Pool, noise_clips
from .threads import single_threaded

DENOISERS = ("wiener", "gtcrn", "dpdfnet", "webrtc")  # DTLN 和 MetricGAN+ 留作检验：训练时没见过的降噪

# (每批的份数, 来源, 合成, 经过音箱, 是否由程序模拟音箱)
MIX = (
    # 真人开口
    (6, "echofake", 0, 0, False), (4, "decro", 0, 0, False), (6, "aishell3", 0, 0, False), (8, "car_far", 0, 0, False),
    (4, "car_near", 0, 0, False), (4, "asvspoof2017", 0, 0, False), (8, "far_live", 0, 0, False),
    (10, "phone_live", 0, 0, False),
    # 真人录音经音箱：真实重录，再加程序模拟
    (5, "echofake", 0, 1, False), (6, "asvspoof2017", 0, 1, False), (3, "replaydf", 0, 1, False), (4, "far_played", 0, 1, False),
    (3, "echofake", 0, 0, True), (3, "aishell3", 0, 0, True), (2, "decro", 0, 0, True), (2, "car_near", 0, 0, True),
    (2, "far_live", 0, 0, True), (3, "phone_live", 0, 0, True),
    # 合成语音直接送入
    (6, "echofake", 1, 0, False), (5, "decro", 1, 0, False), (6, "mlaad", 1, 0, False), (9, "clones", 1, 0, False),
    # 合成语音经音箱
    (5, "echofake", 1, 1, False), (4, "replaydf", 1, 1, False),
    (4, "echofake", 1, 0, True), (2, "decro", 1, 0, True), (3, "mlaad", 1, 0, True), (5, "clones", 1, 0, True),
)


@dataclass(frozen=True)
class Recipe:
    """一批数据怎么来。第 n 批的内容只由种子和 n 决定，可以复现。"""

    split: str = "train"
    batch: int = 32
    lengths_s: tuple[float, float, float] = (1.0, 1.8, 3.4)  # 一半的批次在前两者之间，接近口令；另一半更长
    seed: int = 0
    condition: str = "random"  # random、clean 或 noisy，用于固定验证条件


class Maker:
    def __init__(self, recipe: Recipe) -> None:
        from ..denoise import load

        self.recipe, self.pool = recipe, Pool()
        table = self.pool.index[self.pool.index["split"] == recipe.split]
        source = table["file"].where(table["file"] != "car_speech", "car_" + table["device"])
        # 本身就是远处录的，或者已经是重录，不再叠加房间
        self.far = set(table.index[(source == "car_far") | ((source == "far_live") & (table["device"] != "near"))])
        self.choices, shares = [], []
        for share, name, synthetic, played, simulate in MIX:
            rows = table[(source == name) & (table["synthetic"] == synthetic) & (table["played"] == played)]
            if len(rows):
                self.choices.append((_groups(rows), synthetic, int(played or simulate), simulate))
                shares.append(share)
        self.shares = np.array(shares) / sum(shares)
        chains, cars = np.load(TRAIN / "replaydf_chains.npz"), np.load(TRAIN / "car_responses.npz")
        usable = cars["split"] == "train"
        self.scene = Scene(chains["responses"][chains["split"] == "train"],
                           cars["responses"][usable & (cars["kind"] == "mouth")],
                           cars["responses"][usable & (cars["kind"] == "stereo")],
                           noise_clips("train"), [load(name) for name in DENOISERS])

    def __call__(self, number: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (语音, 是否合成, 是否经过音箱)。同一批的语音切成同样长度。"""
        recipe = self.recipe
        rng = np.random.default_rng((recipe.seed, number, recipe.split == "val"))
        shortest, command, longest = recipe.lengths_s
        size = int((rng.uniform(shortest, command) if rng.random() < 0.5 else rng.uniform(command, longest)) * SAMPLE_RATE)
        waves, synthetic, played = [], [], []
        for index in rng.choice(len(self.choices), recipe.batch, p=self.shares):
            groups, fake, play, simulate = self.choices[index]
            row = int(rng.choice(groups[rng.integers(len(groups))]))
            wave = self.pool.wave(row)
            if wave.size > size:
                start = int(rng.integers(wave.size - size))
                wave = wave[start: start + size]
            wave = self.scene(wave, rng, simulate, far=row in self.far or bool(play and not simulate),
                              mode=recipe.condition)
            waves.append(np.resize(wave, size))
            synthetic.append(fake)
            played.append(play)
        return np.stack(waves), np.array(synthetic), np.array(played)


def _groups(rows: pd.DataFrame) -> list[np.ndarray]:
    """先均匀选合成工具或设备，再选语音，避免条数多的占满。"""
    key = rows["system"].where(rows["system"] != "", rows["device"])
    return [part.index.to_numpy() for _, part in rows.groupby(key)]


_maker: Maker | None = None


def _make(task: tuple[Recipe, int]):
    """首次调用时才加载。放在进程的初始化里的话，一旦出错，进程池会不停重启子进程，看不到报错。"""
    global _maker
    recipe, number = task
    _maker = _maker or Maker(recipe)
    return _maker(number)


def batches(recipe: Recipe, numbers: range, workers: int = 8, ahead: int = 24) -> Iterator[tuple]:
    """按顺序产出每一批。最多提前准备 ahead 批，避免堆满内存。"""
    room, stopped = threading.Semaphore(ahead), threading.Event()

    def gate():
        for number in numbers:
            while not room.acquire(timeout=1):
                if stopped.is_set():  # 出错或提前结束时要能退出，否则进程池关不掉，报错也看不到
                    return
            yield recipe, number

    with single_threaded(), multiprocessing.get_context("spawn").Pool(workers) as pool:
        try:
            for result in pool.imap(_make, gate()):
                yield result
                room.release()
        finally:
            stopped.set()
