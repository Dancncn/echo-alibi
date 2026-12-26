"""路径和固定参数。"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("ECHO_ALIBI_HOME", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

PHRASES = ("打开后备厢", "打开车窗", "打开雨刷", "打开座椅按摩")
PHRASE = PHRASES[0]
SAMPLE_RATE = 16_000
