"""训练 Standard v2，使用波形与 log-mel 双分支并蒸馏教师中间层。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from ..config import MODELS, SAMPLE_RATE
from ..metrics import eer
from .feed import Recipe, batches
from .network import load as load_teacher
from .v2_network import StandardV2, load, risk, save

RUNS = MODELS / "train" / "v2_runs"


@dataclass(frozen=True)
class Plan:
    name: str = "standard-v2-smoke"
    steps: int = 1000
    width: int = 320
    batch: int = 16
    workers: int = 6
    check_every: int = 200
    teacher: str = "models/train/runs/third/step6000.pt"
    logit_weight: float = 0.35
    feature_weight: float = 0.35
    recipe: Recipe = field(default_factory=Recipe)


def _to_gpu(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(value).pin_memory().cuda(non_blocking=True) for value in arrays]


def _autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(scores, 1 - truth)


def _distill_logits(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction="batchmean") * temperature**2


def _mel_filterbank(device: torch.device, n_fft: int = 400, bins: int = 64) -> torch.Tensor:
    return AF.melscale_fbanks(n_fft // 2 + 1, 20.0, 7600.0, bins, SAMPLE_RATE,
                              norm="slaney", mel_scale="slaney").to(device).transpose(0, 1)


def log_mel(wave: torch.Tensor, bins: int = 64) -> torch.Tensor:
    window = torch.hann_window(400, device=wave.device, dtype=wave.dtype)
    spectrum = torch.stft(wave, n_fft=400, hop_length=160, win_length=400, window=window,
                          center=True, return_complex=True)
    power = spectrum.abs().square()
    mel = torch.matmul(_mel_filterbank(wave.device, bins=bins), power)
    mel = torch.log(mel.clamp_min(1e-6))
    return (mel - mel.mean(dim=(-2, -1), keepdim=True)) / mel.std(dim=(-2, -1), keepdim=True).clamp_min(1e-4)


def validate(model: StandardV2, held_out: list) -> dict[str, float]:
    model.eval()
    rows = []
    with torch.inference_mode(), _autocast():
        for wave, synthetic, played in held_out:
            wave = _to_gpu(wave)[0]
            mel = log_mel(wave.float()).to(wave.dtype)
            fake, replay = model(wave, mel)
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
        raise RuntimeError("Standard v2 训练需要 CUDA")
    folder = RUNS / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    torch.manual_seed(plan.recipe.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = StandardV2(plan.width).cuda().train()
    teacher = load_teacher(plan.teacher).cuda().eval()
    for value in teacher.parameters():
        value.requires_grad_(False)
    adapter = torch.nn.Linear(512, 1024).cuda()
    parameters = sum(value.numel() for value in model.parameters())
    optimiser = torch.optim.AdamW([*model.parameters(), *adapter.parameters()], lr=2e-4, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=plan.steps, eta_min=2e-6)
    recipe = Recipe(plan.recipe.split, plan.batch, plan.recipe.lengths_s, plan.recipe.seed)
    held_out = list(batches(Recipe("val", batch=plan.batch, seed=1), range(12), workers=min(4, plan.workers)))
    log(f"Standard v2 参数：{parameters / 1e6:.2f}M")
    log(f"开始前：{_show(validate(model, held_out))}")
    history, seen, started = [], [], time.time()
    for step, arrays in enumerate(batches(recipe, range(plan.steps), plan.workers), 1):
        wave, synthetic, played = _to_gpu(*arrays)
        mel = log_mel(wave.float()).to(wave.dtype)
        with _autocast():
            fake, replay = model(wave, mel)
            hard = _loss(fake, synthetic) + _loss(replay, played)
            with torch.inference_mode():
                tfake, treplay, _tlast, _tmixed, tmiddle = teacher.forward_with_features(wave)
            embedding, _middle, _branch = model.forward_features(wave, mel)
            logits = _distill_logits(fake, tfake) + _distill_logits(replay, treplay)
            feature = 1.0 - F.cosine_similarity(adapter(embedding.float()), tmiddle.float().detach(), dim=-1).mean()
            loss = hard + plan.logit_weight * logits + plan.feature_weight * feature
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.parameters(), *adapter.parameters()], 1.0)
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


def evaluate(checkpoint: str | Path, width: int = 320, count: int = 40, batch: int = 16, workers: int = 6) -> dict[str, float]:
    if not torch.cuda.is_available():
        raise RuntimeError("Standard v2 评估需要 CUDA")
    model = load(checkpoint, width).cuda().eval()
    held_out = list(batches(Recipe("val", batch=batch, seed=1), range(count), workers=min(4, workers)))
    result = validate(model, held_out)
    print(f"模型参数：{sum(value.numel() for value in model.parameters()) / 1e6:.2f}M，验证样本数：{count * batch}")
    print(_show(result))
    return result


def _show(scores: dict[str, float]) -> str:
    return "，".join(f"{name} {value:.1%}" for name, value in scores.items())
