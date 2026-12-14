import os
import sys

import numpy as np
import torch

from genpoint3d.data.clips import split, stream
from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import scored, summary
from genpoint3d.model.tracker.data import clip_inputs, near, point_inputs, scene
from genpoint3d.model.tracker.network import carried
from genpoint3d.model.tracker.train import INPUT, MODE, Model, run


class Variant(Model):
    def __init__(self, weights, owners, poses):
        super().__init__()
        self.net.load_state_dict(torch.load(weights, map_location=self.device), strict=False)
        self.owners, self.poses = owners, poses

    @torch.no_grad()
    def predict(self, clip):
        T = len(clip.frames)
        s = scene(clip.name, T)
        anchor, query_t = torch.from_numpy(clip.query_xyz).float(), torch.from_numpy(clip.query_t).long()
        pred = anchor[None].repeat(T, 1, 1)
        tracked = torch.nonzero(near(s, anchor, query_t))[:, 0]
        uv = (torch.from_numpy(clip.query_xy).float()[tracked] + 0.5) / torch.tensor([s["hw"][1], s["hw"][0]])
        batch = clip_inputs(s, self.device) | point_inputs(s, anchor[tracked], query_t[tracked], torch.from_numpy(clip.query_xy).float()[tracked], self.device)
        with self.autocast():
            paths, member, _ = run(self.net, batch, rollout=True)
        S = paths.shape[3]
        if self.poses == "true":
            paths = carried(s["rotations"][None].to(self.device), s["centres"][None].to(self.device), batch["anchor"], batch["query_t"])
        if self.owners == "true":
            h, w = s["labels"].shape[1:]
            at = (uv * torch.tensor([w, h])).long()
            label = s["labels"][query_t[tracked], at[:, 1].clamp(0, h - 1), at[:, 0].clamp(0, w - 1)]
            hit = label[:, None] == s["ids"][None]
            slot = torch.where(hit.any(1), hit.float().argmax(1), S).to(self.device)
        else:
            slot = member[0].argmax(-1)
        on = slot < S
        path = torch.zeros(T, len(tracked), 3, device=self.device)
        path[:, on] = paths[0, :, on, slot[on]]
        pred[:, tracked] = ((path * TRAJ_SCALE_DISP + batch["anchor"][0][None]) * s["unit"]).cpu()
        return pred[:clip.length].double().numpy(), np.ones((clip.length, len(anchor)), bool)


val = split(os.path.expanduser("~/scratch"), "val")[:10]
for owners, poses in (("model", "model"), ("true", "model"), ("model", "true"), ("true", "true")):
    model = Variant(sys.argv[1], owners, poses)
    result = summary([scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)])
    print(f"owners {owners}, poses {poses}: " + ", ".join(f"{k} {v[0]:.4f}" for k, v in result.items()), flush=True)
