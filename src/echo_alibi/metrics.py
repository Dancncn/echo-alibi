"""等错误率、AUC、比例和区间。约定：分数越高越属于正类。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class Rate:
    """total 条里有 hits 条。"""

    hits: int
    total: int

    @property
    def value(self) -> float:
        return self.hits / self.total if self.total else math.nan

    @property
    def interval(self) -> tuple[float, float]:
        """95% Wilson 区间。样本越少越宽。"""
        if not self.total:
            return 0.0, 1.0
        z2, n, p = 1.96**2, self.total, self.value
        centre = (p + z2 / (2 * n)) / (1 + z2 / n)
        half = math.sqrt(z2) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
        return max(0.0, centre - half), min(1.0, centre + half)

    def __str__(self) -> str:
        return f"{self.value:.0%}（{self.hits}/{self.total}）" if self.total else "待测"


@dataclass(frozen=True)
class Separation:
    """两组分数能分开到什么程度。eer 越接近 0.5，越等于瞎猜。"""

    eer: float
    low: float
    high: float
    threshold: float
    n_negative: int
    n_positive: int


def eer(negative: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    """返回 (等错误率, 阈值)。分数 >= 阈值判为正类，阈值取相邻两个分数的中点。"""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    if negative.size == 0 or positive.size == 0:
        raise ValueError("两组都要有样本才能算等错误率")
    scores = np.concatenate([negative, positive])
    labels = np.concatenate([np.zeros(negative.size), np.ones(positive.size)])
    order = np.argsort(scores, kind="stable")
    scores, labels = scores[order], labels[order]
    miss = np.concatenate([[0.0], np.cumsum(labels) / positive.size])
    false_alarm = np.concatenate([[1.0], 1 - np.cumsum(1 - labels) / negative.size])
    cuts = np.concatenate([[scores[0] - 1], (scores[1:] + scores[:-1]) / 2, [scores[-1] + 1]])
    # 分数相同的样本不能从中间切开
    valid = np.concatenate([[True], scores[1:] != scores[:-1], [True]])
    gap = np.where(valid, np.abs(miss - false_alarm), np.inf)
    best = int(np.argmin(gap))
    return float((miss[best] + false_alarm[best]) / 2), float(cuts[best])


def auc(negative: np.ndarray, positive: np.ndarray) -> float:
    """两组各随便挑一条，正类得分更高的概率。1 是完全分开，0.5 等于瞎猜。"""
    ranks = rankdata(np.concatenate([negative, positive]))
    wins = ranks[len(negative):].sum() - len(positive) * (len(positive) + 1) / 2
    return float(wins / (len(negative) * len(positive)))


def separation(negative, positive, rounds: int = 1000, seed: int = 0) -> Separation:
    """等错误率加 95% 自助法区间。"""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    value, threshold = eer(negative, positive)
    rng = np.random.default_rng(seed)
    draws = [
        eer(rng.choice(negative, negative.size), rng.choice(positive, positive.size))[0]
        for _ in range(rounds)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return Separation(value, float(low), float(high), threshold, negative.size, positive.size)
