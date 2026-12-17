import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from genpoint3d.model.fourd.data import clip
from genpoint3d.model.fourd.fit import rigid_tracks
from genpoint3d.model.fourd.pi4_train import Pi4Train

FRAMES = slice(0, 24, 2)
CELL = 4
MOVED_M = 0.01


def example(name, device):
    c = clip(name)
    return {"rgb": c["rgb"][FRAMES].float().div(255)[None].to(device), "world": c["world"][FRAMES].permute(0, 3, 1, 2).to(device),
            "later": c["later"][FRAMES].flatten(1, 2).to(device), "labels": c["labels"][0].flatten().to(device), "to_first": c["E"][0].to(device)}


def lifted(tracks, world, to_first):  # the lift, with the true depth and camera: each tracked pixel read off the true point map of its frame, in frame 0's camera
    grid = tracks / CELL / (world.shape[-1] - 1) * 2 - 1
    points = F.grid_sample(world, grid, align_corners=True).permute(0, 2, 3, 1).flatten(1, 2)
    return points @ to_first[:3, :3].T + to_first[:3, 3]


def outputs(model, e):
    out = model(e["rgb"], query_frame=0)
    raw = lifted(out["tracks_2d"][0, :, ::CELL, ::CELL].float(), e["world"], e["to_first"])
    weight = out["visibility"][0, :, ::CELL, ::CELL].float().flatten(1)
    return raw, rigid_tracks(raw, weight, torch.zeros(raw.shape[1], dtype=torch.long, device=raw.device), e["labels"])


def errors(points, e):
    later = e["later"]
    gap = (points - later).norm(dim=-1) / later.norm(dim=-1).clamp_min(1e-6)
    moving = (later - later[:1]).norm(dim=-1) > MOVED_M
    return gap.mean(), gap[moving].mean(), gap[~moving].mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = Pi4Train.from_pretrained().to(device)
    data = [example(name, device) for name in args.clips]
    trained = {k for k, q in model.named_parameters() if q.requires_grad}
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
    first = 0
    if args.resume:
        saved = torch.load(args.out / "last.pt", map_location=device)
        model.load_state_dict(saved["trained"], strict=False)
        opt.load_state_dict(saved["opt"])
        first = saved["step"] + 1
    start = time.time()
    for step in range(first, args.steps + 1):
        e = data[step % len(data)]
        raw, fitted = outputs(model, e)
        loss, moving, still = errors(fitted, e)
        if step % args.every == 0:
            r = errors(raw.detach(), e)
            print(f"{step} {time.time() - start:.0f}s fitted all / moving / still {loss.item():.4f} / {moving.item():.4f} / {still.item():.4f}"
                  f"  raw {r[0].item():.4f} / {r[1].item():.4f} / {r[2].item():.4f}", flush=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.save_every == 0:
            torch.save({"trained": {k: v for k, v in model.state_dict().items() if k in trained}, "opt": opt.state_dict(), "step": step}, args.out / "next.pt")
            (args.out / "next.pt").replace(args.out / "last.pt")


if __name__ == "__main__":
    main()
