"""One raw clip, reframed into the frame-0 camera, in metres: what the cache is made from."""

from dataclasses import dataclass

import torch


@dataclass
class ModelInputs:
    seq_id: str
    frames: torch.Tensor
    depths: torch.Tensor
    intrinsics: torch.Tensor
    extrinsics: torch.Tensor
    traj: torch.Tensor
    visibility: torch.Tensor
    query_uv: torch.Tensor
    query_t: torch.Tensor
    up: torch.Tensor
    fps: float
    segment: torch.Tensor | None = None
    centre: torch.Tensor | None = None
