"""Step 2, motion loss: each body's fitted move into a frame against its object's."""

from typing import Optional

import torch

from genpoint3d.train.tools.engine import REFITS, posed
from genpoint3d.train.tools.kabsch import MIN_POSE_POINTS, kabsch, robust_kabsch, turn_matrix
from genpoint3d.train.tools.world import World
from genpoint3d.network.tools.body_objects import body_objects


def _steady_kabsch(w: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> tuple:
    with torch.no_grad():
        start, _, _, s = kabsch(w, src, dst)
    src, dst = src.expand(*w.shape, 3), dst.expand(*w.shape, 3)
    mean = lambda x: (w[..., None] * x).sum(-2) / w.sum(-1).clamp_min(1e-6)[..., None]
    ms, md = mean(src), mean(dst)
    turned = (start[..., None, :, :] @ (src - ms[..., None, :])[..., None])[..., 0]
    left = dst - md[..., None, :] - turned
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    spread = (w[..., None, None] * ((turned * turned).sum(-1)[..., None, None] * eye
                                    - turned[..., :, None] * turned[..., None, :])).sum(-3)
    damping = 1e-4 * spread.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-12
    pull = (w[..., None] * torch.linalg.cross(turned, left)).sum(-2)
    nudge = torch.linalg.solve(spread + damping * eye, pull[..., None])[..., 0]
    return turn_matrix(nudge) @ start, ms, md, s


def motion_loss(world: World, t: int, pos: torch.Tensor, seen: torch.Tensor, segment: torch.Tensor,
                turns: torch.Tensor, places: torch.Tensor) -> Optional[torch.Tensor]:
    if t == 0 or not len(world.seed) or not len(turns):
        return None
    with torch.autocast(device_type=pos.device.type, enabled=False):
        members = world._members().float()
        seen = seen.float() * ~world.imagined
        weight = members * seen
        backed = ((weight > 0) * seen).sum(-1) >= MIN_POSE_POINTS
        thing = body_objects(members, segment, len(turns))
        taught = backed & (world.first < t) & (thing >= 0)
        if not taught.any():
            return None
        k, thing = torch.nonzero(taught)[:, 0], thing[taught]
        place = world.place.float()
        turn, ms, md, _ = robust_kabsch(weight[k], place[None], pos.float()[None], REFITS, fit=_steady_kabsch)
        centre = md - (turn @ ms[..., None])[..., 0]
        was = posed(world.turn[t - 1, k, None], world.centre[t - 1, k, None], place[None])
        moved = turns[thing, t] @ turns[thing, t - 1].transpose(-1, -2)
        truly = (moved[:, None] @ (was - places[thing, t - 1, None])[..., None])[..., 0] + places[thing, t, None]
        said = posed(turn[:, None], centre[:, None], place[None])
        share = members[k] / members[k].sum(-1, keepdim=True).clamp_min(1e-6)
        return ((said - truly).norm(dim=-1) * share).sum(-1).mean()
