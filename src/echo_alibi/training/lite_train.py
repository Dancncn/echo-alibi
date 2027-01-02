"""训练端侧轻量双头模型的第一版流程。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..config import MODELS
from ..metrics import eer
from .feed import Recipe, batches
from .lite_network import LiteTwoHeads, load, risk, save
from .network import load as load_teacher

RUNS = MODELS / "train" / "lite_runs"


@dataclass(frozen=True)
class Plan:
    name: str = "lite-smoke"
    steps: int = 1000
    width: int = 192
    batch: int = 32
    workers: int = 6
    check_every: int = 200
    teacher: str = ""
    distill_weight: float = 0.25
    recipe: Recipe = field(default_factory=Recipe)


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def _autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else torch.autocast("cpu", enabled=False)


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)


def _distill(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction="batchmean") * temperature**2


def validate(model: LiteTwoHeads, held_out: list) -> dict[str, float]:
    model.eval()
    rows = []
    with torch.inference_mode(), _autocast():
        for wave, synthetic, played in held_out:
            fake, play = model(_to_gpu(wave)[0])
            rows.append(np.stack([risk(fake).float().cpu(), risk(play).float().cpu(), synthetic, played]))
    model.train()
    fake, play, synthetic, played = np.concatenate(rows, axis=1)
    real = synthetic == 0
    pairs = {
        "合成": (fake, real, ~real),
        "合成，经音箱": (fake, real & (played == 1), ~real & (played == 1)),
        "回放": (play, played == 0, played == 1),
        "回放，真人": (play, real & (played == 0), real & (played == 1)),
    }
    return {name: eer(score[normal], score[attack])[0] for name, (score, normal, attack) in pairs.items()}


def train(plan: Plan = Plan(), log=print) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("轻量训练仍需要 CUDA。当前 Conda 环境没有看到可用 GPU")
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = LiteTwoHeads(plan.width).cuda().train()
    teacher = None
    if plan.teacher:
        teacher = load_teacher(plan.teacher).cuda().eval()
        for value in teacher.parameters():
            value.requires_grad_(False)
    parameters = sum(value.numel() for value in model.parameters())
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=plan.steps, eta_min=2e-6)
    recipe = Recipe(plan.recipe.split, plan.batch, plan.recipe.lengths_s, plan.recipe.seed)
    held_out = list(batches(Recipe("val", batch=plan.batch, seed=1), range(12), workers=min(4, plan.workers)))
    log(f"轻量模型参数：{parameters / 1e6:.2f}M")
    log(f"开始前：{_show(validate(model, held_out))}")
    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(batches(recipe, range(plan.steps), plan.workers), 1):
        wave, synthetic, played = _to_gpu(*arrays)
        with _autocast():
            fake, play = model(wave)
            loss = _loss(fake, synthetic) + _loss(play, played)
            if teacher is not None:
                with torch.inference_mode():
                    teacher_fake, teacher_play = teacher(wave)
                loss = loss + plan.distill_weight * (_distill(fake, teacher_fake) + _distill(play, teacher_play))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        seen.append(loss.detach().float())
        if step % 50 == 0:
            speed = step / (time.time() - started)
            log(f"{step}/{plan.steps} 损失 {torch.stack(seen).mean():.3f}，每秒 {speed:.2f} 步，预计还需 {(plan.steps - step) / speed / 60:.1f} 分钟")
            seen.clear()
        if step % plan.check_every == 0 or step == plan.steps:
            scores = validate(model, held_out)
            history.append({"step": step} | scores)
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False, encoding="utf-8-sig")
            save(model, folder / f"step{step}.pt")
            log(f"第 {step} 步验证：{_show(scores)}")
    return folder


def evaluate(checkpoint: str | Path, width: int = 192, count: int = 40, batch: int = 32,
             workers: int = 6, log=print) -> dict[str, float]:
    if not torch.cuda.is_available():
        raise RuntimeError("轻量评估需要 CUDA。当前 Conda 环境没有看到可用 GPU")
    model = load(checkpoint, width).cuda().eval()
    parameters = sum(value.numel() for value in model.parameters())
    held_out = list(batches(Recipe("val", batch=batch, seed=1), range(count), workers=min(4, workers)))
    result = validate(model, held_out)
    log(f"模型参数：{parameters / 1e6:.2f}M，验证批次：{count}，样本数：{count * batch}")
    log(_show(result))
    return result


def _show(scores: dict[str, float]) -> str:
    return "，".join(f"{name} {value:.1%}" for name, value in scores.items())
