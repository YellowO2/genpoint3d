from dataclasses import dataclass

import torch

from genpoint3d.week14.train.tools.farthest_first import GAP


@dataclass
class ScoreSettings:
    device: torch.device
    amp: bool = False
    window: int = 0
    overlap: int = 0
    schedule: str = "ffbb"
    space: str = "3d"
    oracle_axis: str = ""
    scaling: str = "median"
    min_motion_px: float = 0.0
    cutoff: int = 0
    fill: int = 0
    spawn_gap: float = GAP

    @classmethod
    def of_run(cls, settings, device: torch.device, amp: bool, cutoff: int, **kw) -> "ScoreSettings":
        return cls(device=device, amp=amp, window=settings.window, overlap=settings.overlap, schedule=settings.schedule,
                   cutoff=cutoff, spawn_gap=getattr(settings, "spawn_gap", GAP), **kw)
