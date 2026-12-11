from dataclasses import dataclass
from pathlib import Path

import torch

from genpoint3d.train.Settings import Settings
from genpoint3d.train.data.ClipDataset import ClipDataset
from genpoint3d.train.model.PointDiT import PointDiT
from genpoint3d.train.model.build_model import build_model


@dataclass
class Run:
    model: PointDiT
    settings: Settings
    step: int

    @classmethod
    def load(cls, path, device: torch.device) -> "Run":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        settings = Settings.saved(ckpt["args"])
        model = build_model(settings, ckpt["model"]["frame_proj.weight"].shape[1]).to(device)
        model.load_state_dict(ckpt["model"])
        return cls(model.eval(), settings, ckpt["step"])

    def dataset(self, clips, frames, points: int | None = None, query_before: int = 0) -> ClipDataset:
        if isinstance(clips, (str, Path)):
            clips = sorted(Path(clips).expanduser().glob("*.pt"))
        if not clips:
            raise SystemExit("no cached clips to score")
        return ClipDataset(clips, points or self.settings.points, resample=False, frames=Path(frames),
                           query_before=query_before)
