"""Step 2, motion validation: the motion errors of a val pass, summed up and shown."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from genpoint3d.network.motion_errors import COLUMNS

SUBSETS = {"moving, seen frames": (1, 0), "moving, future frames": (1, 1), "still, seen frames": (0, 0),
           "still, future frames": (0, 1)}
WIDTH = 16


@dataclass
class MotionTally:
    save_to: Optional[Path]
    rows: list = field(default_factory=list)
    sought: int = 0
    found: int = 0
    losses: list = field(default_factory=list)
    evals: list = field(default_factory=list)

    def add(self, rows: np.ndarray, sought: int, found: int) -> None:
        self.rows.append(rows)
        self.sought += sought
        self.found += found

    def summary(self) -> dict:
        rows = np.concatenate(self.rows) if self.rows else np.zeros((0, len(COLUMNS)))
        out = {"train_motion_loss": float(np.mean(self.losses)) if self.losses else None,
               "moving_objects_found": self.found / self.sought if self.sought else None, "clips": len(self.rows)}
        for name, (moving, future) in SUBSETS.items():
            chosen = rows[(rows[:, 0] == moving) & (rows[:, 1] == future)]
            out[name] = {"body_frames": len(chosen),
                         **{c: _median(chosen[:, i]) for i, c in enumerate(COLUMNS) if i >= 2}}
        return out

    def close(self, step: int) -> str:
        s = {"step": step, **self.summary()}
        self.evals.append(s)
        if self.save_to is not None:
            self.save_to.write_text(json.dumps(self.evals))
        self.rows, self.sought, self.found, self.losses = [], 0, 0, []
        return _table(s)


def _median(values: np.ndarray):
    kept = values[~np.isnan(values)]
    return float(np.median(kept)) if len(kept) else None


def _table(s: dict) -> str:
    loss = "-" if s["train_motion_loss"] is None else f"{s['train_motion_loss']:.4f}"
    found = "-" if s["moving_objects_found"] is None else f"{s['moving_objects_found']:.3f}"
    lines = [f"motion, step {s['step']}, {s['clips']} clips: train motion loss {loss}, moving objects given a body {found}",
             f"{'median per body-frame':28}" + "".join(f"{c:>{WIDTH}}" for c in ("body_frames", *COLUMNS[2:]))]
    for name in SUBSETS:
        row = s[name]
        cell = lambda v: f"{'-' if v is None else f'{v:.2f}':>{WIDTH}}"
        lines.append(f"{name:28}{row['body_frames']:>{WIDTH}}" + "".join(cell(row[c]) for c in COLUMNS[2:]))
    return "\n".join(lines)
