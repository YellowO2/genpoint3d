"""Step 2, motion labels: a Kubric clip's objects' true motion, from its MOVi-F twin."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from genpoint3d.harness.clips import load
from genpoint3d.network.Motion import Motion
from genpoint3d.tools.kubric_models import moves, poses


@dataclass
class MotionTruth:
    motion: Motion
    moving: torch.Tensor
    segment: torch.Tensor

    @classmethod
    def load(cls, raw: Path, objects: Path, name: str, near: torch.Tensor) -> Optional["MotionTruth"]:
        found = objects / f"{name}.npz"
        if not (raw / name).exists() or not found.exists():
            return None
        o = np.load(found)
        _, truth = load(raw / name, "true", "forecasting")
        raw_segment = np.load(raw / name / f"{name}.npy", allow_pickle=True).item()["segment"]
        turn, place = (torch.from_numpy(x) for x in poses(o))
        T = turn.shape[1]
        turn = torch.cat([torch.eye(3, dtype=turn.dtype).expand(1, T, 3, 3), turn]).transpose(0, 1)
        place = torch.cat([torch.zeros(1, T, 3, dtype=place.dtype), place]).transpose(0, 1)
        moving = torch.cat([torch.zeros(1, dtype=torch.bool), torch.from_numpy(moves(o))])
        segment = torch.from_numpy(raw_segment[truth.points]).long()[near]
        first = torch.zeros(place.shape[1], dtype=torch.long)
        return cls(Motion.from_poses(place, turn, first, truth.fps), moving, segment)
