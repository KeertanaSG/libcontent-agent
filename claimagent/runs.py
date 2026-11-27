"""Layout of one sweep on disk. Every stage reads and writes JSON here, so any stage can be re-run alone.

runs/<sweep_id>/
  sweep.json              metadata (device, country, start/end time)
  events.jsonl            live-session events: shelf changes, user facts, transcript lines
  frames/                 high-res keyframes: f_<ms>.jpg   (frame_ref = "frames/f_<ms>.jpg")
  frames/index.jsonl      one line per frame: ms, path, blur, glare, shelf
  sweep.mp4|webm          full recording (frame_ref timestamps point into it)
  stages/<stage>.json     output of each pipeline stage
  stats.jsonl             latency + token usage per call (claimagent.instrument)
  claim_packet.json       final packet
  report.html             human-readable report
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RUNS_DIR


@dataclass(frozen=True)
class Run:
    root: Path

    @classmethod
    def open(cls, sweep_id_or_path: str | Path) -> "Run":
        p = Path(sweep_id_or_path)
        root = p if p.is_dir() else RUNS_DIR / str(sweep_id_or_path)
        if not root.is_dir():
            raise FileNotFoundError(f"No run at {root}")
        return cls(root)

    @classmethod
    def create(cls, sweep_id: str) -> "Run":
        root = RUNS_DIR / sweep_id
        (root / "frames").mkdir(parents=True, exist_ok=True)
        (root / "stages").mkdir(exist_ok=True)
        return cls(root)

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    def stage_path(self, stage: str) -> Path:
        return self.root / "stages" / f"{stage}.json"

    def write_stage(self, stage: str, data: Any) -> Path:
        path = self.stage_path(stage)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        return path

    def read_stage(self, stage: str) -> Any:
        path = self.stage_path(stage)
        if not path.exists():
            raise FileNotFoundError(f"Stage {stage!r} has not run for {self.id} (missing {path})")
        return json.loads(path.read_text())

    def has_stage(self, stage: str) -> bool:
        return self.stage_path(stage).exists()

    def read_json(self, name: str, default: Any = None) -> Any:
        path = self.root / name
        return json.loads(path.read_text()) if path.exists() else default

    def write_json(self, name: str, data: Any) -> Path:
        path = self.root / name
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        return path

    def read_jsonl(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def append_jsonl(self, name: str, record: dict) -> None:
        with (self.root / name).open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
