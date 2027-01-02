"""用明确的 J-SpAW enrollment 真人样本做设备域难例微调。

J-SpAW 的 ``enrol=True`` 子集不是固定检验集；固定检验脚本只使用 ``enrol=False``。
这里仅把 enrollment 真人作为训练难例，避免把测试集音频泄漏到训练中。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..audio import TARGET_DBFS, prepare, set_level
from ..config import MODELS, SAMPLE_RATE
from .compress_train import validate
from . import augment
from .feed import Recipe, batches
from .network import risk
from .pools import decode
from .pretrained_student import freeze_encoder, load_student

RUNS = MODELS / "train" / "hard_negative_runs"


@dataclass(frozen=True)
class Plan:
    name: str = "xlsr12-jspaw-hard-negative"
    steps: int = 800
    student: str = "models/train/compress_runs/xlsr12-compress/step1500.pt"
    teacher: str = "models/train/pretrained_runs/xlsr16-noise-finetune/step2000.pt"
    student_layers: int = 12
    teacher_layers: int = 16
    train_last_layers: int = 4
    batch: int = 2
    hard_batch: int = 2
    workers: int = 6
    check_every: int = 200
    learning_rate: float = 2e-6
    hard_weight: float = 1.0
    hard_replay_weight: float = 1.0
    augment_hard: bool = True
    logit_distill_weight: float = 0.05
    recipe: Recipe = field(default_factory=Recipe)
    hard_data: str = "models/public/jspaw.parquet"


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)


def _kd(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction="batchmean") * temperature**2


def _load_hard_waves(path: str | Path) -> list[np.ndarray]:
    table = pd.read_parquet(path)
    rows = table[table["enrol"]].copy()
    if rows.empty:
        raise ValueError("J-SpAW 没有可用的 enrol 真人难例")
    waves = []
    for data in rows["data"]:
        wave, rate = decode(data)
        waves.append(prepare(wave, rate).wave.astype(np.float32, copy=False))
    return waves


def _hard_condition(wave: np.ndarray, rng: np.random.Generator, enabled: bool) -> np.ndarray:
    if not enabled:
        return wave
    if rng.random() < 0.75:
        wave = augment.room(wave, rng)
    if rng.random() < 0.65:
        wave = augment.microphone(wave, rng)
    if rng.random() < 0.40:
        wave = augment.auto_gain(wave, rng)
    if rng.random() < 0.25:
        name = list(augment.CODECS)[int(rng.integers(len(augment.CODECS)))]
        wave = augment.codec(set_level(wave, TARGET_DBFS), name,
                             int(augment.between(rng, *augment.CODECS[name][1:])))
    return set_level(np.asarray(wave, dtype=np.float32), TARGET_DBFS)


def _hard_batch(waves: list[np.ndarray], rng: np.random.Generator, count: int, size: int,
                augment_hard: bool) -> np.ndarray:
    result = []
    for _ in range(count):
        wave = _hard_condition(waves[int(rng.integers(len(waves)))], rng, augment_hard)
        if wave.size >= size:
            start = int(rng.integers(wave.size - size + 1))
            wave = wave[start:start + size]
        result.append(np.resize(wave, size).astype(np.float32, copy=False))
    return np.stack(result)


def train(plan: Plan = Plan(), log=print) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("难例微调需要 CUDA")
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = load_student(plan.student, plan.student_layers).cuda().train()
    teacher = load_student(plan.teacher, plan.teacher_layers).cuda().eval()
    for value in teacher.parameters():
        value.requires_grad_(False)
    freeze_encoder(model, plan.train_last_layers)
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=plan.learning_rate, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=plan.steps, eta_min=1e-7)
    held_out = list(batches(Recipe("val", batch=plan.batch, seed=1), range(20), workers=min(4, plan.workers)))
    hard_waves = _load_hard_waves(plan.hard_data)
    normal_batches = batches(Recipe(plan.recipe.split, plan.batch, plan.recipe.lengths_s,
                                    plan.recipe.seed, plan.recipe.condition), range(plan.steps), plan.workers)
    log(f"难例真人样本：{len(hard_waves)} 条，可训练参数：{sum(v.numel() for v in parameters) / 1e6:.2f}M")
    log(f"开始前：{_show(validate(model, held_out))}")

    rng = np.random.default_rng(plan.recipe.seed + 17)
    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(normal_batches, 1):
        wave, synthetic, played = arrays
        size = wave.shape[1]
        hard_wave = _hard_batch(hard_waves, rng, plan.hard_batch, size, plan.augment_hard)
        full_wave, full_synthetic, full_played = _to_gpu(
            np.concatenate([wave, hard_wave]),
            np.concatenate([synthetic, np.zeros(plan.hard_batch, np.int64)]),
            np.concatenate([played, np.zeros(plan.hard_batch, np.int64)]),
        )
        normal_count = wave.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake, replay = model(full_wave)
            hard_synthetic_loss = _loss(fake[normal_count:], full_synthetic[normal_count:])
            hard_replay_loss = _loss(replay[normal_count:], full_played[normal_count:])
            hard_loss = hard_synthetic_loss + plan.hard_replay_weight * hard_replay_loss
            normal_loss = _loss(fake[:normal_count], full_synthetic[:normal_count]) + \
                          _loss(replay[:normal_count], full_played[:normal_count])
            with torch.inference_mode():
                tfake, treplay = teacher(full_wave[:normal_count])
            normal_loss += plan.logit_distill_weight * (_kd(fake[:normal_count], tfake) +
                                                       _kd(replay[:normal_count], treplay))
            loss = normal_loss + plan.hard_weight * hard_loss
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimiser.step()
        schedule.step()
        seen.append(loss.detach().float())
        if step % 50 == 0:
            speed = step / (time.time() - started)
            log(f"{step}/{plan.steps} 损失 {torch.stack(seen).mean():.3f}，每秒 {speed:.2f} 步，预计还需 {(plan.steps-step)/speed/60:.1f} 分钟")
            seen.clear()
        if step % plan.check_every == 0 or step == plan.steps:
            scores = validate(model, held_out)
            history.append({"step": step} | scores)
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False, encoding="utf-8-sig")
            torch.save({name: value.half() if value.is_floating_point() else value
                        for name, value in model.state_dict().items()}, folder / f"step{step}.pt")
            log(f"第 {step} 步验证：{_show(scores)}")
    return folder


def _show(scores: dict[str, float]) -> str:
    return "，".join(f"{name} {value:.1%}" for name, value in scores.items())


__all__ = ["Plan", "train"]
