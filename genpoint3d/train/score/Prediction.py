from dataclasses import dataclass

import torch


@dataclass
class Prediction:
    batch: dict
    visual_mask: torch.Tensor
    tracks: torch.Tensor
    loss: float
    visibility: torch.Tensor | None = None
    groups: torch.Tensor | None = None
    down: torch.Tensor | None = None
    down_scored: torch.Tensor | None = None
    fit: dict | None = None
    asked: torch.Tensor | None = None
