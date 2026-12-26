"""批量评测：逐条打分、按组比较、定阈值、导出 CSV 和运行记录。"""

from __future__ import annotations

import json
import platform
import zlib
from dataclasses import dataclass, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from . import channel, models
from .audio import MIN_VOICED_S, TARGET_DBFS, TRIM_MARGIN_S
from .config import OUTPUTS
from .judge import PRIMARY, Judge, Thresholds
from .metrics import eer, separation
from .scorers import ANTI_SPOOF, GATES, REPLAY, trained_limits
from .store import SHOW, SYNTHETIC, TRIAL, TUNE, Store

MIN_TO_TUNE = 8
MIN_TO_REPORT = 5


@dataclass(frozen=True)
class Comparison:
    name: str
    negative: str
    positive: str
    stage: str
    question: str
    models: tuple[str, ...] = ANTI_SPOOF


_WITH_REPLAY = tuple(dict.fromkeys((*GATES, *ANTI_SPOOF)))
COMPARISONS = (
    Comparison("读文件", "A", "B", "raw", "直接读文件，能否认出合成"),
    Comparison("只限频带", "A", "B", "band", "扬声器频带变窄的影响"),
    Comparison("只加混响", "A", "B", "reverb", "房间反射的影响"),
    Comparison("只加噪声", "A", "B", "noise", "环境噪声的影响"),
    Comparison("三种叠加", "A", "B", "all", "三种变化一起的影响"),
    Comparison("真实重录", "C", "D", "raw", "主结果：同一套播放和录音条件下，能否认出合成"),
    Comparison("现场对重录克隆", "E", "D", "raw", "实际攻击：真人现场说话，对手用音箱放克隆语音", _WITH_REPLAY),
    Comparison("现场对真人回放", "E", "C", "raw", "实际攻击：对手偷录真人说话，再用音箱播放", _WITH_REPLAY),
)


def score_all(store: Store, judge: Judge, progress=None, stages=tuple(channel.STAGES)) -> pd.DataFrame:
    """给全部测试样本打分。A、B 额外跑一遍软件模拟的各个步骤。"""
    jobs = [(sample, stage) for sample in store.samples(TRIAL)
            for stage in (stages if sample.group in "AB" else ("raw",))]
    rows = []
    for index, (sample, stage) in enumerate(jobs):
        if progress:
            progress(index, len(jobs), sample.sample_id)
        seed = zlib.crc32(f"{sample.pair}/{stage}".encode())
        verdict = judge.score_sample(sample, stage, seed if stage != "raw" else 0)
        rows.append({
            "sample_id": sample.sample_id, "group": sample.group, "pair": sample.pair,
            "text": sample.text, "split": sample.split, "speaker": sample.speaker, "stage": stage,
            "status": verdict.status, "detail": verdict.detail,
            "decision": verdict.decision, "reason": verdict.reason,
            "similarity": verdict.similarity,
            **{f"risk_{name}": verdict.risk.get(name) for name in _WITH_REPLAY},
            **{f"ms_{name}": verdict.ms.get(name) for name in ("ecapa", *_WITH_REPLAY)},
            "voiced_s": verdict.clip.voiced_s if verdict.clip else None,
            "level_dbfs": verdict.clip.level_dbfs if verdict.clip else None,
            "snr_db": verdict.clip.snr_db if verdict.clip else None,
            "capture": sample.capture, "sha256": sample.sha256,
        })
    return pd.DataFrame(rows)


def counted(scores: pd.DataFrame, limits: Thresholds) -> pd.DataFrame:
    """能拿来评估的样本。用本机录音定过阈值后，只剩没参与定阈值的“展示”样本。"""
    return scores[scores["split"] == SHOW] if limits.tuned else scores


def excess(rows: pd.DataFrame, limits: Thresholds, gates: tuple[str, ...] = GATES) -> pd.Series:
    """各项风险超出自己阈值多少，取最大的一项。大于等于 0 就不放行；有一项没分数就是空值。"""
    return pd.concat([pd.to_numeric(rows[f"risk_{name}"], errors="coerce") - limits.risk[name] for name in gates],
                     axis=1).max(axis=1, skipna=False)


def _pick(scores: pd.DataFrame, group: str, column: str, stage: str = "raw") -> pd.Series:
    rows = scores[(scores["group"] == group) & (scores["stage"] == stage)]
    return pd.to_numeric(rows[column], errors="coerce").dropna()


def tune(scores: pd.DataFrame, current: Thresholds) -> tuple[Thresholds, list[str]]:
    """只用“调阈值”样本定阈值，样本不够的那一项保持不变。

    防伪阈值只看读文件的 A、B。这样才能检验：文件上定好的阈值，搬到重录样本上还准不准。
    """
    result, notes, today = current, [], datetime.now().strftime("%Y-%m-%d")
    scores = scores[scores["split"] == TUNE]
    owner = pd.concat([_pick(scores, group, "similarity") for group in "AE"])
    others = _pick(scores, "F", "similarity")
    if min(len(owner), len(others)) >= MIN_TO_TUNE:
        result = replace(result, speaker=round(eer(others, owner)[1], 4),
                         speaker_origin=f"本机校准 {today}（本人 {len(owner)} 条，其他人 {len(others)} 条）")
    else:
        notes.append(f"声纹阈值未改：调阈值样本有本人 {len(owner)} 条、其他人 {len(others)} 条，各需 {MIN_TO_TUNE} 条")
    counts = {group: len(_pick(scores, group, f"risk_{PRIMARY}")) for group in "AB"}
    if PRIMARY in trained_limits("risk"):
        notes.append("防伪阈值未改：它是用上千条公开的真人语音定的，几条本机录音不足以调整")
    elif min(counts.values()) >= MIN_TO_TUNE:
        limits = {name: round(eer(_pick(scores, "A", f"risk_{name}"), _pick(scores, "B", f"risk_{name}"))[1], 4)
                  for name in ANTI_SPOOF}
        result = replace(result, risk=result.risk | limits,
                         risk_origin=f"本机校准 {today}（A {counts['A']} 条，B {counts['B']} 条）")
    else:
        notes.append(f"防伪阈值未改：调阈值样本有 A {counts['A']} 条、B {counts['B']} 条，各需 {MIN_TO_TUNE} 条")
    return result, notes


def summarise(scores: pd.DataFrame, limits: Thresholds) -> pd.DataFrame:
    """每个比较、每个模型一行。样本不足的标为待测。"""
    rows, scores = [], counted(scores, limits)
    for item in COMPARISONS:
        for name in item.models:
            negative = _pick(scores, item.negative, f"risk_{name}", item.stage)
            positive = _pick(scores, item.positive, f"risk_{name}", item.stage)
            row = {"comparison": item.name, "question": item.question, "model": name,
                   "negative_group": item.negative, "positive_group": item.positive, "stage": item.stage,
                   "n_negative": len(negative), "n_positive": len(positive)}
            limit = row["threshold"] = limits.risk[name]
            # 误报只看真人，漏报只看合成，有一边的样本就先报这一边
            if len(negative) >= MIN_TO_REPORT:
                row["false_alarm"] = float((negative >= limit).mean())
            if len(positive) >= MIN_TO_REPORT:
                row["miss"] = float((positive < limit).mean())
            if min(len(negative), len(positive)) < MIN_TO_REPORT:
                rows.append(row | {"status": "待测"})
                continue
            result = separation(negative, positive)
            rows.append(row | {
                "status": "已测", "eer": result.eer, "eer_low": result.low, "eer_high": result.high,
            })
    columns = ["comparison", "question", "model", "negative_group", "positive_group", "stage", "status",
               "n_negative", "n_positive", "eer", "eer_low", "eer_high", "threshold", "false_alarm", "miss"]
    return pd.DataFrame(rows).reindex(columns=columns)


_PHRASE_COLUMNS = ["phrase", "group", "n", "flagged", "n_voice", "voice_pass", "caught",
                   "similarity_median", "risk_median"]


def by_phrase(scores: pd.DataFrame, limits: Thresholds) -> pd.DataFrame:
    """每句口令、每个组一行。caught 是声纹通过、同时被防伪标为可疑的条数。"""
    rows = counted(scores, limits) if len(scores) else pd.DataFrame(columns=["text", "group", "stage"])
    result = []
    for (phrase, group), part in rows[rows["stage"] == "raw"].groupby(["text", "group"], sort=False):
        similarity = pd.to_numeric(part["similarity"], errors="coerce")
        risk = pd.to_numeric(part[f"risk_{PRIMARY}"], errors="coerce")
        like, flagged = similarity >= limits.speaker, excess(part, limits) >= 0
        result.append({
            "phrase": phrase, "group": group, "n": int(risk.notna().sum()), "flagged": int(flagged.sum()),
            "n_voice": int(similarity.notna().sum()), "voice_pass": int(like.sum()),
            "caught": int((like & flagged).sum()),
            "similarity_median": similarity.median(), "risk_median": risk.median(),
        })
    return pd.DataFrame(result, columns=_PHRASE_COLUMNS)


def pick_cases(scores: pd.DataFrame, limits: Thresholds) -> dict[str, pd.Series | None]:
    """各挑一条：声纹通过但被防伪拦下的，以及判错的。"""
    rows = counted(scores, limits)
    rows = rows[rows["stage"] == "raw"].copy()
    rows["excess"] = excess(rows, limits)
    rows = rows.dropna(subset=["similarity", "excess"])
    rows = rows[rows["similarity"] >= limits.speaker]
    fake, over = rows["group"].isin(SYNTHETIC), rows["excess"] >= 0
    caught = rows[fake & over].sort_values(["group", "excess"], ascending=[False, False])
    missed = rows[fake & ~over].sort_values(["group", "excess"], ascending=[False, True])
    blamed = rows[rows["group"].isin(["A", "E"]) & over].sort_values("excess", ascending=False)
    wrong = missed if len(missed) else blamed
    return {"caught": caught.iloc[0] if len(caught) else None,
            "wrong": wrong.iloc[0] if len(wrong) else None}


def _record(store: Store, scores: pd.DataFrame, limits: Thresholds, notes: list[str]) -> dict:
    """复跑需要的全部条件。"""
    rows = store.samples(TRIAL)
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": str(store.root),
        "thresholds": limits.__dict__,
        "threshold_notes": notes,
        "models": [{"model": item.model, "repo": item.repo, "revision": item.revision,
                    "file": item.filename, "sha256": models.file_sha256(item.path)}
                   for item in models.DETECTION if item.path.is_file()],
        "preprocess": {"sample_rate": 16000, "level_dbfs": TARGET_DBFS, "trim_margin_s": TRIM_MARGIN_S,
                       "min_voiced_s": MIN_VOICED_S},
        "simulation": {"band_hz": channel.BAND_HZ, "rt60_s": channel.RT60_S,
                       "direct_to_reverb_db": channel.DIRECT_TO_REVERB_DB, "snr_db": channel.SNR_DB},
        "phrases": sorted({row.text for row in rows}),
        "counts": {f"{group}/{split}": len([row for row in rows if (row.group, row.split) == (group, split)])
                   for group in "ABCDEF" for split in (TUNE, SHOW)},
        "capture_conditions": {group: sorted({row.capture for row in rows if row.group == group and row.capture})
                               for group in "ABCDEF"},
        "failed_samples": scores.loc[scores["status"] != "正常", ["sample_id", "stage", "status", "detail"]]
                                .to_dict("records") if len(scores) else [],
        "environment": {"python": platform.python_version(), "system": platform.platform()} | {
            name: version(name) for name in ("torch", "onnxruntime-gpu", "speechbrain", "numpy", "soxr", "scipy")},
    }


def run(store: Store, judge: Judge, retune: bool = False, out: Path | None = None, progress=None) -> Path:
    """跑完整个批次，返回结果目录。"""
    from .figure import draw

    scores = score_all(store, judge, progress)
    if scores.empty:
        raise ValueError("还没有测试样本，先录音或导入 A–F 组")
    limits, notes = tune(scores, judge.limits) if retune else (judge.limits, [])
    if limits != judge.limits:
        limits.save(store.root)
        scores = score_all(store, judge)  # 判定结果随新阈值更新，测量值走缓存
    out = out or OUTPUTS / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    summary = summarise(scores, limits)
    scores.to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    by_phrase(scores, limits).to_csv(out / "phrases.csv", index=False, encoding="utf-8-sig")
    (out / "run.json").write_text(
        json.dumps(_record(store, scores, limits, notes), ensure_ascii=False, indent=2), encoding="utf-8")
    draw(counted(scores, limits), summary, limits, pick_cases(scores, limits), out)
    return out
