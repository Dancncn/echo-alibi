"""训练预训练 XLS-R 截断学生模型。"""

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
from .network import load as load_teacher, risk
from .pretrained_student import freeze_encoder, from_teacher

RUNS = MODELS / "train" / "pretrained_runs"


@dataclass(frozen=True)
class Plan:
    name: str = "xlsr16-head"
    steps: int = 3000
    layers: int = 16
    train_last_layers: int = 4
    batch: int = 4
    workers: int = 6
    check_every: int = 250
    teacher: str = "models/train/runs/third/step6000.pt"
    start: str = ""
    learning_rate: float = 1e-4
    condition: str = "random"
    distill_weight: float = 0.10
    recipe: Recipe = field(default_factory=Recipe)


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)


def _kd(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction="batchmean") * temperature**2


def validate(model, held_out: list) -> dict[str, float]:
    model.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for wave, synthetic, played in held_out:
            fake, replay = model(*_to_gpu(wave))
            rows.append(np.stack([risk(fake).float().cpu(), risk(replay).float().cpu(), synthetic, played]))
    model.train()
    fake, replay, synthetic, played = np.concatenate(rows, axis=1)
    real = synthetic == 0
    pairs = {
        "合成": (fake, real, ~real),
        "合成，经音箱": (fake, real & (played == 1), ~real & (played == 1)),
        "回放": (replay, played == 0, played == 1),
        "回放，真人": (replay, real & (played == 0), real & (played == 1)),
    }
    return {name: eer(score[normal], score[attack])[0] for name, (score, normal, attack) in pairs.items()}


def train(plan: Plan = Plan(), log=print) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("预训练学生模型需要 CUDA")
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    from .pretrained_student import load_student
    model = (load_student(plan.start, plan.layers) if plan.start else from_teacher(plan.teacher, plan.layers)).cuda().train()
    freeze_encoder(model, plan.train_last_layers)
    teacher = load_teacher(plan.teacher).cuda().eval()
    for value in teacher.parameters():
        value.requires_grad_(False)
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=plan.learning_rate, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=plan.steps, eta_min=1e-6)
    recipe = Recipe(plan.recipe.split, plan.batch, plan.recipe.lengths_s, plan.recipe.seed, plan.condition)
    held_out = list(batches(Recipe("val", batch=plan.batch, seed=1), range(20), workers=min(4, plan.workers)))
    total = sum(value.numel() for value in model.parameters())
    trainable = sum(value.numel() for value in parameters)
    log(f"预训练学生参数：{total / 1e6:.2f}M，可训练：{trainable / 1e6:.2f}M，层数：{plan.layers}")
    log(f"开始前：{_show(validate(model, held_out))}")
    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(batches(recipe, range(plan.steps), plan.workers), 1):
        wave, synthetic, played = _to_gpu(*arrays)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake, replay = model(wave)
            with torch.inference_mode():
                tfake, treplay = teacher(wave)
            loss = (_loss(fake, synthetic) + _loss(replay, played) +
                    plan.distill_weight * (_kd(fake, tfake) + _kd(replay, treplay)))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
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
            torch.save({name: value.half() if value.is_floating_point() else value
                        for name, value in model.state_dict().items()}, folder / f"step{step}.pt")
            log(f"第 {step} 步验证：{_show(scores)}")
    return folder


def _show(scores: dict[str, float]) -> str:
    return "，".join(f"{name} {value:.1%}" for name, value in scores.items())
