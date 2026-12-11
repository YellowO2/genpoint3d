"""Step 2, motion loss: taught inside the old model's tracker, and the tracker kept."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional
from unittest.mock import patch

import torch

from genpoint3d.train.tools import track
from genpoint3d.network.motion_loss import motion_loss


@dataclass
class Hooked:
    tracker: Optional[track.Tracker] = None
    losses: list = field(default_factory=list)


def _taught(run: track.Tracker, look: track.Look) -> Optional[torch.Tensor]:
    w, n = run.world, look.g.shape[1]
    own = run.model.lookup_pos(look.g[0].float(), run.anchor[0, :n].float())
    alive = look.alive[:, None]
    pos = torch.cat([torch.where(alive, own, w.pos[look.t, :n]), w.pos[look.t, n:]])
    seen = torch.zeros(len(w.body), device=pos.device)
    seen[:n] = torch.sigmoid(look.logits[0].detach().float()) * look.alive
    a = run.answer
    return motion_loss(w, look.t, pos, seen, a.segment, a.turns, a.places)


@contextmanager
def motion_hook(weight: float, scale: float):
    hooked = Hooked()

    class Tracker(track.Tracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            hooked.tracker = self

        def __iter__(self):
            for look in super().__iter__():
                if self.answer is not None and look.i == self.rounds - 1 and torch.is_grad_enabled():
                    loss = _taught(self, look)
                    if loss is not None:
                        loss = loss / self.model.traj_scale / self.T
                        if weight:
                            (weight * scale * loss).backward(retain_graph=True)
                        hooked.losses.append(float(loss.detach()))
                yield look

    with patch.object(track, "Tracker", Tracker):
        yield hooked
