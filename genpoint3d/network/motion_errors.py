"""Step 2, motion validation: each body's motion errors against its object, per frame."""

import numpy as np
import torch

from genpoint3d.network.Motion import Motion
from genpoint3d.network.MotionTruth import MotionTruth

COLUMNS = ("moving", "future", "position_cm", "rotation_deg", "speed_cm_s", "spin_deg_s")


def _angle(rotation: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos(((rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def motion_errors(said: Motion, truth: MotionTruth, body_object: torch.Tensor, given: int) -> np.ndarray:
    k = torch.nonzero(body_object >= 0)[:, 0].cpu()
    thing = body_object.cpu()[k]
    T = said.position.shape[0]
    t = torch.arange(T)[:, None].expand(T, len(k))
    first = said.first.cpu()[k][None]
    pick = lambda x, i: x.cpu()[:, i]
    turn, true_turn = pick(said.rotation, k), pick(truth.motion.rotation, thing)
    since = turn @ turn[first[0], torch.arange(len(k))].transpose(-1, -2)[None]
    true_since = true_turn @ true_turn[first[0], torch.arange(len(k))].transpose(-1, -2)[None]
    gap = lambda a, b: (pick(a, k) - pick(b, thing)).norm(dim=-1)
    moving = truth.moving[thing][None].expand(T, len(k))
    after_first = lambda x: torch.where(t > first, x, torch.nan)
    rows = torch.stack([moving.double(), (t >= given).double(),
                        torch.where(thing[None] > 0, gap(said.position, truth.motion.position) * 100, torch.nan), _angle(since @ true_since.transpose(-1, -2)),
                        after_first(gap(said.speed, truth.motion.speed) * 100),
                        after_first(torch.rad2deg(gap(said.spin, truth.motion.spin)))], -1)
    return rows[t >= first].numpy()
