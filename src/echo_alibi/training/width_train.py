"""训练宽度压缩学生：先保质量，再为后续端侧导出准备候选。"""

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
from .network import risk
from .pretrained_student import load_student
from .width_student import WidthStudent, save

RUNS = MODELS / "train" / "width_runs"


@dataclass(frozen=True)
class Plan:
    name: str = "base12x768-quality"
    steps: int = 2000
    width: int = 768
    layers: int = 12
    preset: str = "wav2vec2_base"
    train_last_layers: int = 0
    batch: int = 2
    workers: int = 6
    check_every: int = 250
    teacher: str = "models/train/pretrained_runs/xlsr16-noise-finetune/step2000.pt"
    learning_rate: float = 1e-5
    logit_distill_weight: float = 0.15
    feature_distill_weight: float = 0.05
    recipe: Recipe = field(default_factory=Recipe)


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)


def _kd(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction="batchmean") * temperature**2


def _freeze_prefix(model: WidthStudent, train_last_layers: int) -> list[torch.nn.Parameter]:
    """可选地只训练 Transformer 末端；0 表示全量微调。"""

    if train_last_layers <= 0:
        return [value for value in model.parameters() if value.requires_grad]
    for value in model.encoder.parameters():
        value.requires_grad_(False)
    for layer in list(model.encoder.encoder.transformer.layers)[-train_last_layers:]:
        layer.requires_grad_(True)
    model.encoder.encoder.transformer.layer_norm.requires_grad_(True)
    model.layer_weights.requires_grad_(True)
    for head in (model.synthetic, model.played):
        for value in head.parameters():
            value.requires_grad_(True)
    return [value for value in model.parameters() if value.requires_grad]


def validate(model: WidthStudent, held_out: list) -> dict[str, float]:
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
        raise RuntimeError("宽度压缩学生需要 CUDA")
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    teacher = load_student(plan.teacher, layers=16).cuda().eval()
    for value in teacher.parameters():
        value.requires_grad_(False)
    if plan.preset == "wav2vec2_base":
        from torchaudio.pipelines import WAV2VEC2_BASE

        base = WAV2VEC2_BASE.get_model()
        model = WidthStudent.from_base(teacher, base, plan.width, plan.layers).cuda().train()
        del base
    else:
        model = WidthStudent.from_teacher(teacher, plan.width, plan.layers).cuda().train()
    parameters = _freeze_prefix(model, plan.train_last_layers)
    # 适配器只用于训练期间的中间特征蒸馏，不会保存到部署模型。
    feature_adapter = torch.nn.Linear(plan.width, 1024, bias=False).cuda()
    parameters += list(feature_adapter.parameters())
    optimiser = torch.optim.AdamW(parameters, lr=plan.learning_rate, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=plan.steps, eta_min=1e-6)
    recipe = Recipe(plan.recipe.split, plan.batch, plan.recipe.lengths_s, plan.recipe.seed, plan.recipe.condition)
    held_out = list(batches(Recipe("val", batch=plan.batch, seed=1), range(20), workers=min(4, plan.workers)))
    total = sum(value.numel() for value in model.parameters())
    trainable = sum(value.numel() for value in parameters)
    log(f"宽度学生参数：{total / 1e6:.2f}M，可训练：{trainable / 1e6:.2f}M，宽度：{plan.width}，层数：{plan.layers}")
    log(f"开始前：{_show(validate(model, held_out))}")

    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(batches(recipe, range(plan.steps), plan.workers), 1):
        wave, synthetic, played = _to_gpu(*arrays)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake, replay, slast, smixed, smiddle = model.forward_with_features(wave)
            with torch.inference_mode():
                tfake, treplay, tlast, tmixed, tmiddle = teacher.forward_with_features(wave)
            logits = _loss(fake, synthetic) + _loss(replay, played)
            logits += plan.logit_distill_weight * (_kd(fake, tfake) + _kd(replay, treplay))
            feature = (1 - F.cosine_similarity(feature_adapter(slast), tlast.detach(), dim=-1).mean())
            feature += (1 - F.cosine_similarity(feature_adapter(smixed), tmixed.detach(), dim=-1).mean())
            feature += (1 - F.cosine_similarity(feature_adapter(smiddle), tmiddle.detach(), dim=-1).mean())
            loss = logits + plan.feature_distill_weight * feature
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
            save(model, folder / f"step{step}.pt")
            log(f"第 {step} 步验证：{_show(scores)}")
    return folder


def _show(scores: dict[str, float]) -> str:
    return "，".join(f"{name} {value:.1%}" for name, value in scores.items())


__all__ = ["Plan", "train", "validate"]
