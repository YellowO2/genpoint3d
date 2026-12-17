import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from genpoint3d.model.fourd.data import clip
from genpoint3d.model.fourd.fit import rigid_tracks

CUES = ("visibility", "track_confidence", "dynamic")
MOVED_M = 0.01


class PointWeight(nn.Module):  # the fit's trust: how much each tracked point at each frame counts in its object's rigid fit
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(CUES), width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, cues):
        return self.net(cues).squeeze(-1).sigmoid()


def example(name, pi4_dir):
    c = clip(name)
    p = {k: torch.from_numpy(v) for k, v in np.load(pi4_dir / f"{name}.npz").items()}
    return {"tracks": p["tracks"].flatten(1, 2), "cues": torch.stack([p[k] for k in CUES], -1).flatten(1, 2),
            "later": c["later"].flatten(1, 2), "labels": c["labels"][0].flatten(), "query_t": torch.zeros(c["labels"][0].numel(), dtype=torch.long)}


def errors(points, e):
    later = e["later"]
    finite = points.isfinite().all(-1)
    scale = (later[0].norm(dim=-1) / points[0].nan_to_num(0).norm(dim=-1).clamp_min(1e-6))[finite[0]].median().detach()
    gap = (points.nan_to_num(0) * scale - later).norm(dim=-1) / later.norm(dim=-1).clamp_min(1e-6)
    moving = ((later - later[:1]).norm(dim=-1) > MOVED_M) & finite
    return gap[finite].mean(), gap[moving].mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--pi4", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    data = [example(name, args.pi4) for name in args.clips]
    for name, e in zip(args.clips, data):
        raw = errors(e["tracks"], e)
        flat = errors(rigid_tracks(e["tracks"], torch.ones_like(e["cues"][..., 0]), e["query_t"], e["labels"]), e)
        trusted = errors(rigid_tracks(e["tracks"], e["cues"][..., 0] * e["cues"][..., 1], e["query_t"], e["labels"]), e)
        print(name, "all / moving, error over distance: Pi4", [round(x.item(), 4) for x in raw], "fit flat", [round(x.item(), 4) for x in flat],
              "fit by Pi4 visibility x confidence", [round(x.item(), 4) for x in trusted], flush=True)
    weigher = PointWeight()
    opt = torch.optim.AdamW(weigher.parameters(), lr=args.lr)
    for step in range(args.steps + 1):
        e = data[step % len(data)]
        loss, moving = errors(rigid_tracks(e["tracks"], weigher(e["cues"]), e["query_t"], e["labels"]), e)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(step, "all", round(loss.item(), 4), "moving", round(moving.item(), 4), flush=True)


if __name__ == "__main__":
    main()
