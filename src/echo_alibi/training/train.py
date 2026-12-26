"""在接近真实的条件下微调：让合成判断经得起音箱、车内噪声和降噪，同时学会认出音箱播放。

训练只用公开数据。本人的录音和克隆、CFAD、ASVspoof 2017 开发集、EchoFake 开放测试集、
ReplayDF 的测试设备、AISHELL-5 的测试说话人都不参与，留给 trial.py 做检验。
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

from ..config import MODELS
from ..metrics import eer
from .feed import DENOISERS, MIX, Recipe, batches
from .network import TwoHeads, from_spectra, load, risk
from .pools import TRAIN

START = MODELS / "candidates" / "spectra-torch" / "model.safetensors"
RUNS = TRAIN / "runs"


@dataclass(frozen=True)
class Plan:
    name: str = "robust"
    start: str = ""  # 接着哪一轮的结果训练，例如 first/step5000；留空就从公开权重开始
    steps: int = 9000
    encoder_rate: float = 2e-5
    head_rate: float = 1e-4
    warmup: int = 400
    workers: int = 10
    check_every: int = 1000
    recipe: Recipe = field(default_factory=Recipe)


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)  # 第 0 个得分代表可疑


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def validate(model: TwoHeads, held_out: list) -> dict[str, float]:
    """用没训练过的说话人、设备和合成工具，看两种判断各自的等错误率。"""
    model.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for wave, synthetic, played in held_out:
            fake, play = model(*_to_gpu(wave))
            rows.append(np.stack([risk(fake).float().cpu(), risk(play).float().cpu(), synthetic, played]))
    model.train()
    fake, play, synthetic, played = np.concatenate(rows, axis=1)
    real = synthetic == 0
    pairs = {"合成": (fake, real, ~real), "合成，经音箱": (fake, real & (played == 1), ~real & (played == 1)),
             "回放": (play, played == 0, played == 1), "回放，真人": (play, real & (played == 0), real & (played == 1))}
    return {name: eer(score[normal], score[attack])[0] for name, (score, normal, attack) in pairs.items()}


def train(plan: Plan = Plan(), log=print) -> Path:
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan) | {"mix": MIX, "denoisers": DENOISERS}, ensure_ascii=False,
                                                 indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.85)  # 宁可报显存不足，也不要溢出到内存里变得极慢
    model = (load(RUNS / f"{plan.start}.pt") if plan.start else from_spectra(START)).cuda().train()
    model.save_memory = True
    model.encoder.feature_extractor.requires_grad_(False)
    encoder = [value for value in model.encoder.parameters() if value.requires_grad]
    heads = [*model.synthetic.parameters(), *model.played.parameters()]
    optimiser = torch.optim.AdamW(
        [{"params": encoder, "lr": plan.encoder_rate}, {"params": heads, "lr": plan.head_rate},
         {"params": [model.layer_weights], "lr": 1e-2, "weight_decay": 0.0}], weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: min(1.0, (step + 1) / plan.warmup) * 0.5 * (1 + np.cos(np.pi * step / plan.steps)) + 1e-3)
    held_out = list(batches(Recipe("val", seed=1), range(40), workers=4))
    log(f"开始前：{_show(validate(model, held_out))}")
    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(batches(plan.recipe, range(plan.steps), plan.workers), 1):
        wave, synthetic, played = _to_gpu(*arrays)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake, play = model(wave)
        loss = _loss(fake, synthetic) + _loss(play, played)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        seen.append(loss.detach())
        if step % 100 == 0:
            speed = step / (time.time() - started)
            log(f"{step}/{plan.steps} 损失 {torch.stack(seen).mean():.3f}，每秒 {speed:.1f} 步，"
                f"还要 {(plan.steps - step) / speed / 60:.0f} 分钟")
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