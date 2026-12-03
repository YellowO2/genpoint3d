"""How a model is scored: how it predicts, and which points count."""

from dataclasses import dataclass

import torch

from genpoint3d.train.tools.farthest_first import GAP


@dataclass
class ScoreSettings:
    device: torch.device
    amp: bool = False
    window: int = 0               # frames tracked at a time, 0 = the whole clip
    overlap: int = 0              # frames each window shares with the one before
    schedule: str = "ffbb"        # the sweeps over the windows
    rounds: int = 0               # looks at each frame of the stored world; 0 = over windows
    space: str = "3d"             # "2d" scores the projections in pixels
    oracle_axis: str = ""         # "x", "y" or "z": that channel set to the truth
    scaling: str = "median"       # the protocol's global rescale, or "none"
    min_motion_px: float = 0.0    # score only points that move more than this
    cutoff: int = 0               # frames from here on get no image; 0 = none
    fill: int = 0                 # points are added up to this many; 0 = none added
    spawn_gap: float = GAP        # the run's

    @classmethod
    def of_run(cls, settings, device: torch.device, amp: bool, cutoff: int, **kw) -> "ScoreSettings":
        world = getattr(settings, "world", 0)
        return cls(device=device, amp=amp, window=settings.window, overlap=settings.overlap, schedule=settings.schedule,
                   cutoff=cutoff, spawn_gap=getattr(settings, "spawn_gap", GAP),
                   rounds=settings.rounds if world else 0, **kw)
