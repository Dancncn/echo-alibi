"""一张可以直接拿去讨论的图：各组风险分布、等错误率变化、两条实例。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .judge import PRIMARY, Thresholds
from .scorers import ANTI_SPOOF, GATES, NAMES
from .store import GROUPS, SYNTHETIC

REAL, FAKE, INK, MUTED = "#2F6B9A", "#D9722E", "#222222", "#8A8A8A"
STEPS = ("读文件", "只限频带", "只加混响", "只加噪声", "三种叠加", "真实重录")
SLOTS = (("A", "raw", 0.0), ("B", "raw", 1.0), ("A", "all", 2.5), ("B", "all", 3.5),
         ("C", "raw", 5.0), ("D", "raw", 6.0), ("E", "raw", 7.5), ("F", "raw", 8.5))
_STYLE = {
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "sans-serif"],
    "axes.unicode_minus": False, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#BBBBBB", "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "none",
}


def headline(summary: pd.DataFrame) -> str:
    """用主模型在“读文件”和“真实重录”两处的等错误率写一句结论。"""
    rows = summary[(summary["model"] == PRIMARY) & (summary["status"] == "已测")].set_index("comparison")
    parts = []
    for name, label in (("读文件", "读文件"), ("真实重录", "扬声器重录")):
        if name in rows.index:
            row = rows.loc[name]
            parts.append(f"{label}等错误率 {row['eer']:.0%}（95% 区间 {row['eer_low']:.0%}–{row['eer_high']:.0%}）")
        else:
            parts.append(f"{label}待测")
    return f"{NAMES[PRIMARY]}：" + "，".join(parts)


def draw(scores: pd.DataFrame, summary: pd.DataFrame, limits: Thresholds,
         cases: dict[str, pd.Series | None], folder: Path) -> list[Path]:
    """scores 只传入参与评估的样本。"""
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(15, 9.2))
        grid = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.46, wspace=0.24,
                                left=0.055, right=0.955, top=0.86, bottom=0.09)
        for row, name in enumerate(ANTI_SPOOF[:2]):  # 第三个接近瞎猜，只留在 CSV 里
            _distribution(fig.add_subplot(grid[row, 0]), scores, limits, name)
        _error_rates(fig.add_subplot(grid[0, 1]), summary)
        _cases(fig.add_subplot(grid[1, 1]), cases, limits)
        fig.text(0.055, 0.955, headline(summary), fontsize=17, weight="bold", color=INK)
        phrases = "、".join(dict.fromkeys(scores["text"]))
        fig.text(0.055, 0.92, (f"口令：{phrases}。" if phrases else "") + "蓝色是真人声音，橙色是合成声音。" + ("定阈值用过的样本不在图里。" if limits.tuned
                                                 else "阈值是初始值，没有用到这些录音。"),
                 fontsize=10.5, color=MUTED)
        paths = [folder / "figure.png", folder / "figure.svg"]
        fig.savefig(paths[0], dpi=170)
        fig.savefig(paths[1])
        plt.close(fig)
    return paths


def _distribution(axis, scores: pd.DataFrame, limits: Thresholds, name: str) -> None:
    rng = np.random.default_rng(0)
    labels = []
    for group, stage, x in SLOTS:
        rows = scores[(scores["group"] == group) & (scores["stage"] == stage)]
        values = pd.to_numeric(rows[f"risk_{name}"], errors="coerce").dropna().to_numpy()
        title = GROUPS[group] if stage == "raw" else "软件模拟"
        labels.append(f"{group}\n{title}\n" + (f"n={len(values)}" if len(values) else "待测"))
        if not len(values):
            continue
        color = FAKE if group in SYNTHETIC else REAL
        axis.scatter(x + rng.uniform(-0.2, 0.2, len(values)), values, s=20, color=color, alpha=0.55, linewidths=0)
        axis.hlines(np.median(values), x - 0.3, x + 0.3, color=color, linewidth=2.6)
    limit = limits.risk[name]
    axis.axhline(limit, color=INK, linewidth=1, linestyle=(0, (5, 4)))
    axis.annotate(f"阈值\n{limit:.1f}", (1, limit), xycoords=("axes fraction", "data"), xytext=(5, 0),
                  textcoords="offset points", ha="left", va="center", fontsize=9.5, color=INK)
    axis.set_xticks([x for *_, x in SLOTS], labels, fontsize=9.5)
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(-0.6, 9.1)
    axis.set_ylabel("合成风险（越高越可疑）")
    role = "用于判定" if name == PRIMARY else "仅作对照"
    origin = limits.risk_origin if name == PRIMARY or limits.tuned else "初始值，未校准"
    axis.set_title(f"{NAMES[name]} 的合成风险（{role}，阈值：{origin}）", loc="left", fontsize=11.5)


def _error_rates(axis, summary: pd.DataFrame) -> None:
    for offset, (name, color) in zip((-0.13, 0.13), ((ANTI_SPOOF[0], INK), (ANTI_SPOOF[1], "#A8A8A8"))):
        rows = summary[summary["model"] == name].set_index("comparison")
        for x, step in enumerate(STEPS):
            row = rows.loc[step]
            if row["status"] != "已测":
                if name == PRIMARY:
                    axis.text(x, 0.03, "待测", ha="center", fontsize=9.5, color=MUTED)
                continue
            axis.vlines(x + offset, row["eer_low"], row["eer_high"], color=color, linewidth=1.6)
            axis.plot(x + offset, row["eer"], "o", color=color, markersize=7)
    for name, color in ((ANTI_SPOOF[0], INK), (ANTI_SPOOF[1], "#A8A8A8")):
        axis.plot([], [], "o", color=color, label=NAMES[name])
    axis.axhline(0.5, color=FAKE, linewidth=1, linestyle=(0, (2, 3)))
    axis.annotate("瞎猜", (1, 0.5), xycoords=("axes fraction", "data"), xytext=(5, 0),
                  textcoords="offset points", ha="left", va="center", fontsize=9.5, color=FAKE)
    axis.set_xticks(range(len(STEPS)), STEPS, fontsize=9.5)
    axis.set_xlim(-0.5, 5.5)
    axis.set_ylim(0, 1)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axis.set_ylabel("等错误率（越低越能分开）")
    axis.set_title("真人和合成还分得开吗（竖线为 95% 区间）", loc="left", fontsize=11.5)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.09), ncols=2, fontsize=9.5)


def _cases(axis, cases: dict[str, pd.Series | None], limits: Thresholds) -> None:
    axis.set_axis_off()
    axis.set_title("两条实例", loc="left", fontsize=11.5)
    wrong = cases["wrong"]
    missed = wrong is not None and wrong["group"] in SYNTHETIC
    blocks = (
        (0.95, "声纹通过，防伪拦下了合成语音", cases["caught"], REAL),
        (0.42, "误判：合成语音被放行" if missed or wrong is None else "误判：真人被当成合成", wrong, FAKE),
    )
    height = 0.11 + 0.085 * (2 + len(GATES))  # 标题加下面几行字
    for top, title, case, color in blocks:
        axis.plot([0, 0], [top - height, top + 0.03], color=color, linewidth=4, transform=axis.transAxes,
                  solid_capstyle="butt", clip_on=False)
        axis.text(0.03, top, title, fontsize=12, weight="bold", va="top", transform=axis.transAxes)
        if case is None:
            axis.text(0.03, top - 0.12, "还没有这种情况", va="top", color=MUTED,
                      transform=axis.transAxes)
            continue
        lines = [
            f"{case['sample_id']}（{GROUPS[case['group']]}，{case['text']}）",
            f"声纹相似度 {case['similarity']:.2f}，阈值 {limits.speaker:.2f}",
            "\n".join(f"{NAMES[name]} 风险 {float(case[f'risk_{name}']):.1f}，阈值 {limits.risk[name]:.1f}" for name in GATES),
        ]
        axis.text(0.03, top - 0.12, "\n".join(lines), va="top", linespacing=1.6, transform=axis.transAxes)
