"""给一条语音打分，再给出模拟授权结果。

结果分三档：没有疑点就放行；有疑点先请用户再确认一次；把握很大时直接拦下。
只有一条线的话，要么误伤真人，要么放过攻击。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .audio import BadAudio, Clip, prepare, read_audio, to_16k
from .channel import simulate
from .config import SAMPLE_RATE
from .scorers import ANTI_SPOOF, GATES, REPLAY, ModelMissing, SpeakerEncoder, load_detectors, trained_limits, voiceprint
from .store import ENROLL, Sample, Store

PRIMARY = ANTI_SPOOF[0]
PASS, CONFIRM, BLOCK, UNSURE = "模拟放行", "需要确认", "模拟拦下", "无法判定"
ADVICE = {CONFIRM: "真实系统这时会请用户念一串随机数字，或检查钥匙是否在附近。"}
OK = "正常"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Thresholds:
    """相似度不低于 speaker 算本人；风险不低于 risk 算有疑点，不低于 block 直接拦下。"""

    # 声纹和 Spectra-AASIST 用模型自带的默认阈值。
    # XLSR-SLS 和 AASIST 没有自带阈值，取 CFAD 中文子集（550 条，截到 1.2 秒）的等错误率点。
    # robust 和 replay 的阈值由 training/calibrate.py 用没参与训练的语音定，不看检验集。
    speaker: float = 0.25
    risk: dict[str, float] = field(default_factory=lambda: {
        "robust": 0.0, REPLAY: 0.0, "spectra-aasist": 1.06, "xlsr-sls": 14.1, "aasist": 3.7} | trained_limits("risk"))
    block: dict[str, float] = field(default_factory=lambda: {"robust": 3.0, REPLAY: 3.0} | trained_limits("block"))
    speaker_origin: str = "模型默认值，未校准"
    risk_origin: str = field(default_factory=lambda: "用公开的真人语音定的，未校准" if trained_limits("risk") else "初始值，未校准")

    @property
    def tuned(self) -> bool:
        """是否用本机录音定过阈值。定过之后，参与定阈值的录音就不能再用来评估。"""
        return not ("未校准" in self.speaker_origin and "未校准" in self.risk_origin)

    @classmethod
    def load(cls, root: Path) -> "Thresholds":
        """没存过的项用初始值，这样换了新模型，旧的阈值文件还能用。"""
        path, initial = root / "thresholds.json", cls()
        if not path.is_file():
            return initial
        saved = json.loads(path.read_text(encoding="utf-8"))
        return cls(**saved | {name: getattr(initial, name) | saved.get(name, {}) for name in ("risk", "block")})

    def save(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "thresholds.json").write_text(
            json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str
    decision: str
    reason: str
    similarity: float | None = None
    risk: dict[str, float | None] = field(default_factory=dict)
    ms: dict[str, float] = field(default_factory=dict)
    clip: Clip | None = None


_DOUBT = {REPLAY: "疑似音箱播放"}


def decide(similarity: float | None, risk: dict[str, float | None], limits: Thresholds) -> tuple[str, str]:
    if similarity is None:
        return UNSURE, "没有声纹分"
    if any(risk.get(name) is None for name in GATES):
        return UNSURE, "没有防伪分"
    doubts = ["声纹不像本人"] if similarity < limits.speaker else []
    doubts += [_DOUBT.get(name, "疑似合成语音") for name in GATES if risk[name] >= limits.risk[name]]
    if any(risk[name] >= limits.block.get(name, float("inf")) for name in GATES):
        return BLOCK, "、".join(doubts)
    return (CONFIRM, "、".join(doubts)) if doubts else (PASS, "声纹和防伪都通过")

@dataclass(frozen=True)
class Measurement:
    """一条语音的原始测量值。和阈值、注册语音都无关，所以可以缓存。"""

    clip: Clip | None
    vector: np.ndarray | None = None
    risk: dict[str, float | None] = field(default_factory=dict)
    ms: dict[str, float] = field(default_factory=dict)
    problems: tuple[tuple[str, str], ...] = ()


class Judge:
    def __init__(self, store: Store, encoder=None, detectors: dict | None = None) -> None:
        self.store = store
        self.encoder = encoder or SpeakerEncoder()
        self.detectors = detectors or load_detectors()
        self._measured: dict[tuple[str, str, int], Measurement] = {}

    @property
    def limits(self) -> Thresholds:
        return Thresholds.load(self.store.root)

    def warm_up(self) -> None:
        """提前加载模型并测完已有样本，打开页面就不用等。缺权重时留给打分阶段报告。"""
        noise = np.random.default_rng(0).normal(0, 0.05, 16_000).astype(np.float32)
        for task in (self.encoder.embed, *(model.risk for model in self.detectors.values())):
            try:
                task(noise)
            except Exception as exc:  # 预热失败不能影响界面启动
                log.warning("预热失败：%s", exc)
        for sample in self.store.samples():
            self.measure_sample(sample)

    def score(self, wave: np.ndarray, rate: int, stage: str = "raw", seed: int = 0) -> Verdict:
        return self._conclude(self._measure(wave, rate, stage, seed))

    def score_file(self, path: str | Path) -> Verdict:
        return self._conclude(self._measure_file(path, "raw", 0))

    def score_sample(self, sample: Sample, stage: str = "raw", seed: int = 0) -> Verdict:
        return self._conclude(self.measure_sample(sample, stage, seed))

    def measure_sample(self, sample: Sample, stage: str = "raw", seed: int = 0) -> Measurement:
        key = (sample.sha256, stage, seed)
        if key not in self._measured:
            result = self._measure_file(self.store.file(sample), stage, seed)
            if result.clip is not None and result.problems:
                return result  # 缺权重、推理出错都可能恢复，不缓存
            self._measured[key] = result
        return self._measured[key]

    def owner_voiceprint(self) -> np.ndarray | None:
        """本人注册语音的平均声纹。还没注册时返回 None。"""
        measured = [(row.sample_id, self.measure_sample(row)) for row in self.store.samples(ENROLL)]
        for sample_id, item in measured:
            if item.vector is None:
                raise ValueError(f"{sample_id} {item.problems[0][1]}")
        return voiceprint([item.vector for _, item in measured]) if measured else None

    def _measure_file(self, path: str | Path, stage: str, seed: int) -> Measurement:
        try:
            wave, rate = read_audio(path)
        except BadAudio as exc:
            return Measurement(None, problems=(("音频无效", str(exc)),))
        return self._measure(wave, rate, stage, seed)

    def _measure(self, wave: np.ndarray, rate: int, stage: str, seed: int) -> Measurement:
        try:
            if stage != "raw":
                wave, rate = simulate(stage, to_16k(wave, rate), seed), SAMPLE_RATE
            clip = prepare(wave, rate)
        except BadAudio as exc:
            return Measurement(None, problems=(("音频无效", str(exc)),))
        problems: list[tuple[str, str]] = []
        ms: dict[str, float] = {}

        def run(name: str, task):
            started = time.perf_counter()
            try:
                value = task(clip.wave)
            except ModelMissing as exc:
                problems.append(("缺少权重", str(exc)))
                return None
            except Exception as exc:  # 单个模型出错不能让整批中断
                log.exception("%s 推理失败", name)
                problems.append(("推理失败", f"{name}：{exc}"))
                return None
            ms[name] = (time.perf_counter() - started) * 1000
            return value

        vector = run("ecapa", self.encoder.embed)
        risk = {name: run(name, model.risk) for name, model in self.detectors.items()}
        return Measurement(replace(clip, wave=clip.wave[:0]), vector, risk, ms, tuple(problems))

    def _conclude(self, item: Measurement) -> Verdict:
        if item.clip is None:
            status, detail = item.problems[0]
            return Verdict(status, detail, UNSURE, status)
        problems, similarity = list(item.problems), None
        try:
            owner = self.owner_voiceprint()
        except ValueError as exc:
            problems.append(("未注册", f"注册语音不可用：{exc}"))
        else:
            if owner is None:
                problems.append(("未注册", "还没有录制本人注册语音"))
            elif item.vector is not None:
                similarity = float(item.vector @ owner)
        decision, reason = decide(similarity, item.risk, self.limits)
        if decision == UNSURE and problems:
            reason = problems[0][0]
        detail = "；".join([text for _, text in problems] + list(item.clip.warnings))
        return Verdict(problems[0][0] if problems else OK, detail, decision, reason, similarity,
                       item.risk, item.ms, item.clip)
