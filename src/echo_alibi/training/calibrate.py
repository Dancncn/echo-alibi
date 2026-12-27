"""给微调后的模型定阈值，再安装到工作台。

只用验证部分的语音：没有参与训练，也不在检验集里。其中 EchoFake 是官方开发集，约七成说话人和训练部分相同。
按真人被误伤的比例来定，不看攻击拦下了多少，免得为了好看的拦截率牺牲真人。
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..scorers import REPLAY, ROBUST
from .feed import Recipe, batches
from .network import TwoHeads, load, risk

CONFIRM_SHARE, BLOCK_SHARE = 0.05, 0.01  # 真人里最多有多少会被要求确认、被直接拦下


def score(model: TwoHeads, count: int = 200, seed: int = 7) -> np.ndarray:
    """返回四列：合成风险、回放风险、是否合成、是否经过音箱。"""
    rows = []
    for wave, synthetic, played in batches(Recipe("val", seed=seed), range(count)):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            fake, play = model(torch.from_numpy(wave).cuda())
        rows.append(np.stack([risk(fake).float().cpu(), risk(play).float().cpu(), synthetic, played], axis=1))
    return np.concatenate(rows)


def limits(scores: np.ndarray) -> dict:
    """两种风险各分一半误伤名额，合起来不超过上限。"""
    live = scores[(scores[:, 2] == 0) & (scores[:, 3] == 0)]
    line = lambda share: {name: round(float(np.quantile(live[:, column], 1 - share / 2)), 2)  # noqa: E731
                          for column, name in enumerate(("robust", REPLAY))}
    return {"risk": line(CONFIRM_SHARE), "block": line(BLOCK_SHARE), "live_clips": len(live)}


def install(checkpoint: Path, log=print) -> dict:
    """定阈值，并把权重和阈值一起放到工作台读取的位置。"""
    result = limits(score(load(checkpoint).cuda().eval())) | {
        "checkpoint": f"{checkpoint.parent.name}/{checkpoint.stem}", "created_at": datetime.now().isoformat(timespec="seconds")}
    ROBUST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, ROBUST)
    ROBUST.with_name("limits.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"已安装 {result['checkpoint']}：需要确认 {result['risk']}，直接拦下 {result['block']}")
    return result
