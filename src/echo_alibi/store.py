"""样本清单：一个 CSV 加一个音频目录，全部在 data/ 下。"""

from __future__ import annotations

import csv
import hashlib
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np

from .audio import write_wav
from .config import DATA, PHRASE

GROUPS = {
    "A": "本人原声",
    "B": "克隆语音",
    "C": "原声重录",
    "D": "克隆重录",
    "E": "本人现场",
    "F": "其他人",
}
SYNTHETIC = frozenset("BD")
REPLAY_AS = {"A": "C", "B": "D"}

ENROLL, REFERENCE, TRIAL = "注册", "克隆参考", "测试"
TUNE, SHOW = "调阈值", "展示"
OWNER = "本人"


@dataclass(frozen=True)
class Sample:
    sample_id: str
    role: str
    group: str
    pair: str
    split: str
    speaker: str
    source_id: str
    path: str
    text: str
    capture: str
    created_at: str
    sha256: str


_COLUMNS = [item.name for item in fields(Sample)]


class Store:
    def __init__(self, root: Path = DATA) -> None:
        self.root = Path(root)
        self.manifest = self.root / "manifest.csv"
        self.trash = self.root / "trash"
        self._lock = threading.RLock()

    def samples(self, role: str | None = None, group: str | None = None) -> list[Sample]:
        if not self.manifest.is_file():
            return []
        with self._lock, self.manifest.open(encoding="utf-8-sig", newline="") as handle:
            rows = [Sample(**{name: row.get(name) or "" for name in _COLUMNS})
                    for row in csv.DictReader(handle)]
        return [row for row in rows
                if (role is None or row.role == role) and (group is None or row.group == group)]

    def get(self, sample_id: str) -> Sample:
        for row in self.samples():
            if row.sample_id == sample_id:
                return row
        raise KeyError(f"没有这个样本：{sample_id}")

    def file(self, sample: Sample) -> Path:
        path = Path(sample.path)
        return path if path.is_absolute() else self.root / path

    def add(self, wave: np.ndarray, rate: int, role: str, group: str = "", speaker: str = OWNER,
            source: Sample | None = None, text: str = PHRASE, capture: str = "") -> Sample:
        if role == TRIAL and group not in GROUPS:
            raise ValueError(f"测试样本必须属于 A–F 组，收到 {group!r}")
        if group in REPLAY_AS.values() and (source is None or REPLAY_AS.get(source.group) != group):
            raise ValueError(f"{group} 组必须指明它重录的是哪条原件")
        with self._lock:
            prefix = {ENROLL: "enroll", REFERENCE: "ref"}.get(role, group)
            pair = source.pair if source else f"{self._next_number(prefix):03d}"
            sample_id = f"{prefix}_{pair}"
            if any(row.sample_id == sample_id for row in self.samples()):
                raise ValueError(f"{sample_id} 已经存在")
            relative = Path("audio") / prefix / f"{sample_id}.wav"
            write_wav(self.root / relative, wave, rate)
            row = Sample(
                sample_id=sample_id, role=role, group=group, pair=pair,
                split=self._split(group, text, source) if role == TRIAL else "", speaker=speaker,
                source_id=source.sample_id if source else "", path=relative.as_posix(), text=text,
                capture=capture, created_at=datetime.now().isoformat(timespec="seconds"),
                sha256=hashlib.sha256((self.root / relative).read_bytes()).hexdigest(),
            )
            self._write([*self.samples(), row])
        return row

    def remove(self, *sample_ids: str) -> list[str]:
        """把样本移到 data/trash；删原件时连同它的重录一起移走。返回移走的编号。"""
        with self._lock:
            for sample_id in sample_ids:
                self.get(sample_id)
            rows = self.samples()
            gone = [row for row in rows if {row.sample_id, row.source_id} & set(sample_ids)]
            self.trash.mkdir(parents=True, exist_ok=True)
            for row in gone:
                if self.file(row).is_file():
                    self.file(row).replace(self.trash / f"{row.sample_id}.wav")
            self._write([row for row in rows if row not in gone])
        return [row.sample_id for row in gone]

    def pending_replays(self) -> list[Sample]:
        """还没有重录版本的 A、B 样本。A、B 交替排列，避免设备状态漂移只影响其中一组。"""
        rows = self.samples(TRIAL)
        done = {row.source_id for row in rows}
        waiting = [row for row in rows if row.group in REPLAY_AS and row.sample_id not in done]
        return sorted(waiting, key=lambda row: (row.pair, row.group))

    def _split(self, group: str, text: str, source: Sample | None) -> str:
        """每句口令每三条里，第三条归“调阈值”，其余归“展示”。重录跟随原件，两者永远在同一边。"""
        if source:
            return source.split
        earlier = sum(row.text == text for row in self.samples(TRIAL, group))
        return TUNE if earlier % 3 == 2 else SHOW

    def _next_number(self, prefix: str) -> int:
        # 回收站里的编号也算用过，避免新原件和旧重录对上号
        names = [row.sample_id for row in self.samples()] + [p.stem for p in self.trash.glob("*.wav")]
        used = [int(name.rsplit("_", 1)[1]) for name in names if name.rsplit("_", 1)[0] == prefix]
        return max(used, default=0) + 1

    def _write(self, rows: list[Sample]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        draft = self.manifest.with_suffix(".tmp")
        with draft.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, _COLUMNS)
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        draft.replace(self.manifest)
