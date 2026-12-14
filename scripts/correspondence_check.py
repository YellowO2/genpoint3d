import os
import sys

import numpy as np
import torch

import genpoint3d.model.tracker.network as network
from genpoint3d.data.clips import split
from genpoint3d.model.tracker.data import example
from genpoint3d.model.tracker.train import CLIP, Model, on

network.ROUNDS = 1
root = os.path.expanduser("~/scratch")
model = Model(fixed=True, root=root)
model.net.load_state_dict(torch.load(sys.argv[1], map_location=model.device), strict=False)
model.net.eval()

calls = []
plain_match = network.Tracker.match


def recorded_match(self, cnn, local, old, position, rotation, radius):
    old_cnn, old_inside, old_xyz = old
    old_local = network.local_of(old_xyz, position, rotation, radius)
    valid = (old_inside[..., 0] > 0.5) & (old_local.norm(dim=-1) <= network.MATCH_GATE)
    new, before = (torch.nn.functional.normalize(self.match_proj(x.float()), dim=-1) for x in (cnn, old_cnn))
    similar = torch.einsum("fsnc,fsmc->fsnm", new, before).masked_fill(~valid[:, :, None], -1e4)
    calls.append((similar.argmax(-1), valid, old_xyz.float()))
    return plain_match(self, cnn, local, old, position, rotation, radius)


network.Tracker.match = recorded_match
rows = {k: [] for k in ("soft", "hard", "best", "still")}
stages = {k: [] for k in ("predicted", "coarse", "position")}
inside, turn = [], []
for path in split(root, "val")[:10]:
    batch, centres, rotations, boxes, boxed, labels = on(example(path.name, fixed=True), model.device)
    calls.clear()
    with torch.no_grad(), model.autocast():
        out = model.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
    radius, centres = batch["radius"][0].float(), centres[0].float()
    T, S = centres.shape[:2]
    for k in stages:
        stages[k].append(((out[k][0].float() - centres).norm(dim=-1) / radius).flatten())
    turn.append(torch.rad2deg(torch.arccos(((torch.einsum("tsij,tsij->ts", out["rotation"][0].float(), rotations.float()) - 1) / 2).clamp(-1, 1))).flatten())
    window = out["window"][0].float()
    H, W = labels.shape[-2:]
    ys, xs = (torch.arange(n, device=labels.device).float().add(0.5) / n for n in (H, W))
    within = ((xs >= window[..., 0, None]) & (xs <= window[..., 2, None]))[..., None, :] & ((ys >= window[..., 1, None]) & (ys <= window[..., 3, None]))[..., :, None]
    area = labels.sum((-2, -1)).float()
    inside.append(((labels & within).sum((-2, -1)).float() / area.clamp_min(1))[area > 0])
    truth = network.crop(labels.float(), window, network.GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > 0.5

    def in_object(xyz, t):
        return torch.einsum("sji,snj->sni", rotations[t].float(), xyz.float() - centres[t][:, None]) / radius[:, None, None]

    for t in range(1, T):
        now_xyz = out["cell_xyz"][0, t].float()
        now = in_object(now_xyz, t)
        for r, then in enumerate((t - 1, 0)):
            best_cell, valid, old_xyz = calls[2 * t + r]
            best_cell, valid, old_xyz = best_cell[0], valid[0], old_xyz[0]
            use = truth[t] & out["matched_found"][0, t, :, r]
            old = in_object(old_xyz, then)
            gap = (old[:, None] - now[:, :, None]).abs().sum(-1).masked_fill(~valid[:, None], float("inf"))
            hard = torch.gather(old, 1, best_cell[..., None].expand(-1, -1, 3))
            errors = {"soft": (in_object(out["matched"][0, t, :, r], then) - now).abs().sum(-1),
                      "hard": (hard - now).abs().sum(-1), "best": gap.amin(-1), "still": (in_object(now_xyz, then) - now).abs().sum(-1)}
            for k, e in errors.items():
                rows[k].append((r, e[use]))

for r, name in enumerate(("previous frame", "frame 0")):
    print(name, {k: round(torch.cat([e for i, e in v if i == r]).mean().item(), 3) for k, v in rows.items()})
    best = torch.cat([e for i, e in rows["best"] if i == r])
    print(f"  best possible match within 0.1 radii: {(best < 0.1).float().mean().item():.3f}")
print("centre error over radius, median:", {k: round(torch.cat(v).median().item(), 3) for k, v in stages.items()})
share = torch.cat(inside)
print(f"share of the true mask inside the window: median {share.median().item():.3f}, object-frames under 0.9: {(share < 0.9).float().mean().item():.3f}")
print(f"turn error deg: median {torch.cat(turn).median().item():.1f}, mean {torch.cat(turn).mean().item():.1f}")
