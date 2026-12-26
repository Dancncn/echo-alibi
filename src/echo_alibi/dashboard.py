"""仪表盘：用当前全部样本回答“声音克隆防伪做到了没有”。

结论只看比例和它的 95% 区间。样本不够时说“还不能判断”，不给结论。
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluate import by_phrase, counted, excess, score_all
from .judge import PRIMARY, Judge, Thresholds
from .metrics import Rate, Separation, separation
from .scorers import ANTI_SPOOF, GATES, NAMES
from .store import ENROLL, GROUPS, SYNTHETIC, TRIAL, Store

# 及格线是本项目自己定的，不是行业标准。改这里，仪表盘的结论就会跟着变。
MIN_BLOCKED = 0.90
MAX_HURT = 0.10
MIN_COUNT = 10

YES, NO, UNCLEAR, PENDING = "做到了", "没做到", "还说不准", "待测"
_TONE = {YES: "yes", NO: "no", UNCLEAR: "unclear", PENDING: "pending"}

CSS = """
.dash {display:grid; gap:16px}
.dash .card {border:1px solid var(--border-color-primary); border-radius:12px; padding:16px 20px}
.dash .soft {color:var(--neutral-500)}
.dash h2, .dash h3, .dash p {margin:0}
.dash .answer {border-left:7px solid #8a8f98; padding:18px 22px}
.dash .answer h2 {font-size:1.9rem; margin-bottom:4px}
.dash .answer.yes {border-left-color:#1f8a5b} .dash .answer.no {border-left-color:#c2571a}
.dash .answer.unclear {border-left-color:#c79a1b}
.dash .numbers {display:grid; grid-template-columns:repeat(3,1fr); gap:16px}
.dash .numbers b {display:block; font-size:2.3rem; line-height:1.25; font-variant-numeric:tabular-nums}
.dash .split {display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:16px}
.dash table {width:100%; border:0 !important; border-collapse:collapse; margin-top:10px; font-variant-numeric:tabular-nums}
.dash tr {border:0 !important; background:none !important}
.dash th {text-align:left; font-weight:500; color:var(--neutral-500); white-space:nowrap}
.dash th, .dash td {padding:9px 14px 9px 0 !important; border:0 !important; vertical-align:top}
.dash tr + tr td {border-top:1px solid var(--border-color-primary) !important}
.dash .tag {white-space:nowrap; font-weight:600}
.dash .tag.yes {color:#1f8a5b} .dash .tag.no {color:#c2571a} .dash .tag.unclear {color:#a87f0f}
.dash .tag.pending {color:var(--neutral-500)}
.dash svg {width:100%; height:auto; display:block; margin-top:8px}
.dash .legend {display:flex; flex-wrap:wrap; gap:6px 18px; margin-top:6px}
.dash .dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; box-sizing:border-box}
@media (max-width:900px) {.dash .numbers, .dash .split {grid-template-columns:1fr}}
"""


@dataclass(frozen=True)
class Scene:
    name: str
    about: str
    fake: str
    real: str
    fooled: Rate  # 攻击里，骗过声纹的
    blocked: Rate  # 骗过声纹的攻击里，没有被放行的
    passed: Rate  # 攻击里，最终放行的
    hurt: Rate  # 真人里，被防伪误伤的
    gap: Separation | None

    @property
    def missing(self) -> list[str]:
        need = []
        for group, rate in ((self.fake, self.fooled), (self.real, self.hurt)):
            if rate.total < MIN_COUNT:
                need.append(f"{group} {GROUPS[group]}还差 {MIN_COUNT - rate.total} 条")
        if self.fooled.total >= MIN_COUNT > self.blocked.total:
            need.append(f"骗过声纹的攻击只有 {self.blocked.total} 条，不够检验防伪")
        return need

    @property
    def state(self) -> str:
        # 有一项已经确定不达标，就不必等另一项的样本
        if self.blocked.total >= MIN_COUNT and self.blocked.interval[1] < MIN_BLOCKED:
            return NO
        if self.hurt.total >= MIN_COUNT and self.hurt.interval[0] > MAX_HURT:
            return NO
        if self.missing:
            return PENDING
        if self.blocked.interval[0] >= MIN_BLOCKED and self.hurt.interval[1] <= MAX_HURT:
            return YES
        return UNCLEAR

    @property
    def facts(self) -> str:
        hurt = f"误伤了 {self.hurt} 的真人" if self.hurt.total else "真人误伤还没测"
        what = "克隆" if self.fake in SYNTHETIC else "录音回放"
        return f"防伪拦下了 {self.blocked} 骗过声纹的{what}，{hurt}，最终放行 {self.passed} 的{what}。"


_SCENES = (
    ("读文件", "克隆文件直接送进系统", "B", "A", GATES),
    ("实际使用", "对手用音箱放克隆，真人现场说", "D", "E", GATES),
    ("偷录回放", "对手偷录真人说话，再用音箱播放", "C", "E", GATES),
    # 两边都经过音箱，所以只看合成检测，回放检测本来就该把两边都标出来
    ("重录对照", "真人和克隆都经过同一套音箱、麦克风", "D", "C", (PRIMARY,)),
)


def scenes(scores: pd.DataFrame, limits: Thresholds) -> list[Scene]:
    rows = counted(scores, limits) if len(scores) else scores
    result = []
    for name, about, fake, real, gates in _SCENES:
        attacks, people = (_group(rows, group, limits, gates) for group in (fake, real))
        known = attacks.dropna(subset=["similarity", "excess"]) if len(attacks) else attacks
        fooled = known[known["similarity"] >= limits.speaker] if len(known) else known
        caught = int((fooled["excess"] >= 0).sum()) if len(fooled) else 0
        over = people["excess"].dropna() if len(people) else pd.Series(dtype=float)
        enough = min(len(known), len(over)) >= MIN_COUNT
        result.append(Scene(
            name, about, fake, real,
            fooled=Rate(len(fooled), len(known)), blocked=Rate(caught, len(fooled)),
            passed=Rate(len(fooled) - caught, len(known)),
            hurt=Rate(int((over >= 0).sum()), len(over)),
            gap=separation(over, known["excess"], rounds=300) if enough else None,
        ))
    return result


def _group(rows: pd.DataFrame, group: str, limits: Thresholds, gates: tuple[str, ...]) -> pd.DataFrame:
    if not len(rows):
        return rows
    picked = rows[(rows["group"] == group) & (rows["stage"] == "raw")].copy()
    return picked.assign(similarity=pd.to_numeric(picked["similarity"], errors="coerce"),
                         excess=excess(picked, limits, gates))

def answer(items: list[Scene], enrolled: bool) -> tuple[str, str, str]:
    """返回 (状态, 标题, 说明)。以“实际使用”为准。"""
    if not enrolled:
        return PENDING, "还不能判断", "先录“注册本人声纹”。没有它，就不知道克隆像不像你。"
    by_name = {item.name: item for item in items}
    use, file = by_name["实际使用"], by_name["读文件"]
    if use.state == PENDING:
        need = "还缺：" + "；".join(dict.fromkeys((file.missing if file.state == PENDING else []) + use.missing)) + "。"
        if file.state == NO:
            return NO, "读文件时没做到，实际使用还没测", f"克隆文件直接送进系统时，{file.facts}要判断实际使用，{need}"
        known = {YES: "读文件时已经拦得住克隆。", UNCLEAR: "读文件时的结果还说不准。"}.get(file.state, "")
        return PENDING, "还不能判断", known + need
    title = {YES: "做到了", NO: "没做到", UNCLEAR: "还说不准"}[use.state]
    tail = {YES: "只对这套设备和这批录音成立。", NO: "", UNCLEAR: "多录一些样本，区间才会收窄。"}[use.state]
    return use.state, title, f"克隆经音箱播放后，{use.facts}{tail}"


def render(store: Store, judge: Judge) -> str:
    """整个仪表盘的 HTML。只测新样本，其余用缓存。"""
    limits = judge.limits
    scores = score_all(store, judge, stages=("raw",))
    items = scenes(scores, limits)
    state, title, text = answer(items, bool(store.samples(ENROLL)))
    main = items[1] if items[1].fooled.total and items[1].hurt.total else items[0]
    basis = ("阈值用部分录音校准过，这里只统计没参与校准的“展示”样本。" if limits.tuned else
             "阈值还是初始值，没用到你的录音，所以全部样本都计入。")
    return (
        f'<div class="dash"><div class="card answer {_TONE[state]}"><h2>{title}</h2><p>{html.escape(text)}</p></div>'
        f'<div class="numbers">'
        f'{_number("只有声纹时，克隆能通过", main.fooled, main.name)}'
        f'{_number("加上防伪后，克隆还能通过", main.passed, main.name)}'
        f'{_number("真人被防伪误伤", main.hurt, main.name)}</div>'
        f'<div class="split"><div class="card"><h3>每条录音落在哪里</h3>{_scatter(scores, limits)}</div>'
        f'<div class="card"><h3>四种场景</h3>{_scene_table(items)}'
        f'<p class="soft" style="margin-top:10px">及格线：拦下至少 {MIN_BLOCKED:.0%} 骗过声纹的攻击，误伤不超过 {MAX_HURT:.0%} 的真人。'
        f'95% 区间整体过线才算做到。{basis}</p></div></div>'
        f'{_phrase_card(scores, limits)}'
        f'<div class="card"><h3>最近的录音</h3>{_recent(store, judge)}</div></div>'
    )


def _number(label: str, rate: Rate, scene: str) -> str:
    low, high = rate.interval
    detail = f"{scene}，{rate.hits}/{rate.total} 条，95% 区间 {low:.0%}–{high:.0%}" if rate.total else f"{scene}，还没有样本"
    return (f'<div class="card"><span>{label}</span><b>{f"{rate.value:.0%}" if rate.total else "待测"}</b>'
            f'<span class="soft">{detail}</span></div>')


def _scene_table(items: list[Scene]) -> str:
    rows = "".join(
        f'<tr><td><b>{item.name}</b><br><span class="soft">{item.fake} 对 {item.real}，{item.about}</span></td>'
        f"<td>{item.blocked}</td><td>{item.hurt}</td>"
        f'<td>{f"{item.gap.eer:.0%}" if item.gap else "待测"}</td>'
        f'<td class="tag {_TONE[item.state]}">{item.state}</td></tr>' for item in items)
    return ("<table><tr><th>场景</th><th>拦下攻击</th><th>误伤真人</th><th>等错误率</th><th>结论</th></tr>"
            f"{rows}</table>")


def _phrase_card(scores: pd.DataFrame, limits: Thresholds) -> str:
    """每句口令一行。只有一句时和上面的合计重复，不显示。"""
    table = by_phrase(scores, limits)
    names = list(dict.fromkeys(table["phrase"]))
    if len(names) < 2:
        return ""

    def rate(name: str, groups: str, hits: str, total: str) -> Rate:
        rows = table[(table["phrase"] == name) & table["group"].isin(list(groups))]
        return Rate(int(rows[hits].sum()), int(rows[total].sum()))

    body = "".join(
        f"<tr><td><b>{html.escape(name)}</b></td>"
        f"<td>{rate(name, 'AE', 'voice_pass', 'n_voice')}</td><td>{rate(name, 'AE', 'flagged', 'n')}</td>"
        f"<td>{rate(name, 'B', 'voice_pass', 'n_voice')}</td><td>{rate(name, 'B', 'caught', 'voice_pass')}</td>"
        f"<td>{rate(name, 'D', 'caught', 'voice_pass')}</td></tr>" for name in names)
    return ('<div class="card"><h3>按口令看</h3><table><tr><th>口令</th><th>本人通过声纹</th><th>本人被防伪误伤</th>'
            f"<th>克隆通过声纹</th><th>拦下克隆（读文件）</th><th>拦下克隆（重录后）</th></tr>{body}</table></div>")


_COLOR = {"A": "#2f6b9a", "C": "#2f6b9a", "E": "#2f6b9a", "F": "#8a8f98", "B": "#d9722e", "D": "#d9722e"}
_RING = frozenset("CD")
_SPAN = (-10.0, 10.0)


def _scatter(scores: pd.DataFrame, limits: Thresholds) -> str:
    left, right, top, bottom, width, height = 52, 12, 14, 44, 660, 400
    x = lambda v: left + (np.clip(v, -0.2, 1) + 0.2) / 1.2 * (width - left - right)  # noqa: E731
    low, high = _SPAN
    y = lambda v: height - bottom - (np.clip(v, low, high) - low) / (high - low) * (height - top - bottom)  # noqa: E731
    limit_x, limit_y = x(limits.speaker), y(0)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="声纹相似度与防伪风险散点图" font-size="13" fill="currentColor">',
             f'<rect x="{limit_x:.1f}" y="{limit_y:.1f}" width="{width - right - limit_x:.1f}" '
             f'height="{height - bottom - limit_y:.1f}" fill="#1f8a5b" opacity="0.09"/>']
    for value in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{x(value):.1f}" y="{height - bottom + 18}" text-anchor="middle" opacity=".6">{value:g}</text>')
    for value in np.linspace(low, high, 5):
        parts.append(f'<text x="{left - 8}" y="{y(value) + 4:.1f}" text-anchor="end" opacity=".6">{value:g}</text>'
                     f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="currentColor" opacity=".1"/>')
    parts.append(f'<g stroke="currentColor" stroke-dasharray="5 4" opacity=".7"><line x1="{limit_x:.1f}" x2="{limit_x:.1f}" y1="{top}" y2="{height - bottom}"/>'
                 f'<line x1="{left}" x2="{width - right}" y1="{limit_y:.1f}" y2="{limit_y:.1f}"/></g>')
    parts.append(f'<text x="{width - right - 6}" y="{height - bottom - 9}" text-anchor="end" opacity=".75">放行区</text>'
                 f'<text x="{width - right - 6}" y="{top + 14}" text-anchor="end" opacity=".75">像本人，但防伪拦下</text>'
                 f'<text x="{left + 6}" y="{height - bottom - 9}" opacity=".75">声纹没通过</text>'
                 f'<text x="{(left + width) / 2:.0f}" y="{height - 6}" text-anchor="middle" opacity=".75">声纹相似度（右边更像本人）</text>'
                 f'<text transform="translate(14 {(top + height - bottom) / 2:.0f}) rotate(-90)" text-anchor="middle" opacity=".75">防伪风险，超出阈值多少（上面更可疑）</text>')
    shown = scores.assign(excess=excess(scores, limits)).dropna(subset=["similarity", "excess"]) if len(scores) else scores
    for values in shown.to_dict("records"):
        group, similarity, risk = values["group"], float(values["similarity"]), values["excess"]
        each = "，".join(f"{NAMES[name]} {float(values[f'risk_{name}']):.1f}" for name in GATES)
        look = (f'fill="none" stroke="{_COLOR[group]}" stroke-width="2"' if group in _RING
                else f'fill="{_COLOR[group]}" opacity=".75"')
        parts.append(f'<circle cx="{x(similarity):.1f}" cy="{y(risk):.1f}" r="5" {look}><title>{values["sample_id"]} {GROUPS[group]}，{html.escape(str(values["text"]))}\n'
                     f'声纹 {similarity:.2f}，{each}\n{values["decision"]}</title></circle>')
    if not len(shown):
        parts.append(f'<text x="{(left + width) / 2:.0f}" y="{height / 2 - 20:.0f}" text-anchor="middle" font-size="15">还没有可以画的样本</text>')
    parts.append("</svg>")
    legend = "".join(
        f'<span><i class="dot" style="{f"border:2px solid {_COLOR[group]}" if group in _RING else f"background:{_COLOR[group]}"}"></i>'
        f"{group} {name}</span>" for group, name in GROUPS.items())
    return "".join(parts) + f'<div class="legend">{legend}</div>'


_SHOWN = tuple(dict.fromkeys((*GATES, *ANTI_SPOOF)))


def _recent(store: Store, judge: Judge, count: int = 8) -> str:
    rows = store.samples()[::-1][:count]
    if not rows:
        return '<p class="soft" style="margin-top:10px">还没有录音。到“录音比对”页录第一条。</p>'
    cells = []
    for row in rows:
        verdict = judge.score_sample(row)
        trial = row.role == TRIAL
        similarity = f"{verdict.similarity:.2f}" if trial and verdict.similarity is not None else "—"
        risk = {name: f"{value:.1f}" if value is not None else "—" for name, value in verdict.risk.items()}
        what = f"{row.group} {GROUPS[row.group]}" if trial else row.role
        decision = f"{verdict.decision}（{verdict.reason}）" if trial else "不参与判定"
        text = row.text if len(row.text) <= 12 else row.text[:11] + "…"
        cells.append(f"<tr><td>{row.sample_id}</td><td>{html.escape(what)}</td><td>{html.escape(text)}</td><td>{similarity}</td>"
                     + "".join(f"<td>{risk.get(name, '—')}</td>" for name in _SHOWN) +
                     f"<td>{html.escape(decision)}</td><td class=\"soft\">{row.created_at[5:16].replace('T', ' ')}</td></tr>")
    return ("<table><tr><th>编号</th><th>用途</th><th>内容</th><th>声纹相似度</th>"
            + "".join(f"<th>{NAMES[name]} 风险{'' if name in GATES else '（对照）'}</th>" for name in _SHOWN)
            + f"<th>模拟结果</th><th>时间</th></tr>{''.join(cells)}</table>")
