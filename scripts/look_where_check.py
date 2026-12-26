import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from genpoint3d.model.data import MOVI, listed
from genpoint3d.model.shape_slots import FRAMES, LENS, LOOK_BLOCKS, LOOK_POINTS, MASK, NEAREST, NOTE, PATCHES, RATE, WIDTH, Clips, LookBlock, Pose, far_turns, meshes_freed_early, on_gpu, rate_share, shuffled_forever, together, true_masks, turn_from_6d, turned_since_start, turning_error

ROUNDS, SIDE_OFF, DISTANCE_OFF = 3, 0.029, 0.078


def camera_path(numbers):
    x, y, shift = numbers[:, :3], numbers[:, 3:6], numbers[:, 6:]
    return torch.stack([x, y, torch.linalg.cross(x, y)], -1), shift


class ClipsInMetres(Clips):
    def __getitem__(self, i):
        notes, camera, truth = super().__getitem__(i)
        true = torch.from_numpy(np.linalg.inv(np.load(MOVI / f"{self.names[i]}.camera.npz")["extrinsics"])[:, :3, 3]).float()
        camera[:, 6:] *= (true * camera[:, 6:]).sum() / camera[:, 6:].square().sum()
        return notes, camera, truth


def landing(points, turns, shifts, camera):
    towards, eyes = camera
    ahead = torch.einsum("gtij,gpj->gtpi", turns, points)
    seen = torch.einsum("tji,gtpj->gtpi", towards, ahead + shifts[:, :, None] - eyes[:, None])
    depth = seen[..., 2:].clamp_min(NEAREST)
    at = 2 * LENS * seen[..., :2] / depth
    front = -(ahead * F.normalize(shifts - eyes, dim=-1)[:, :, None]).sum(-1, keepdim=True)
    inside = (at.abs() < 1).all(-1, keepdim=True) & (seen[..., 2:] > NEAREST)
    return at, depth, front, inside


class LookWhere(nn.Module):
    def __init__(self):
        super().__init__()
        self.notes = nn.Sequential(nn.LayerNorm(NOTE), nn.Linear(NOTE, WIDTH))
        self.where = nn.Linear(8, WIDTH)
        self.frame = nn.Parameter(torch.randn(FRAMES, 1, WIDTH))
        self.body = nn.Parameter(torch.randn(WIDTH))
        self.blocks = nn.ModuleList(LookBlock() for _ in range(LOOK_BLOCKS))
        self.correct = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 6))
        nn.init.zeros_(self.correct[-1].weight)
        with torch.no_grad():
            self.correct[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0]))

    def tokens(self, notes, points, turns, shifts, size, camera):
        at, depth, front, inside = landing(points, turns, shifts, camera)
        read = F.grid_sample(notes, at.transpose(0, 1), align_corners=False).permute(2, 0, 3, 1)
        where = torch.cat([points[:, None].expand(-1, FRAMES, -1, -1) / size[:, None, None, None], at.clamp(-2, 2), depth.log(), front / size[:, None, None, None], inside.float()], -1)
        return read + self.where(where)

    def forward(self, notes, cameras, truths, turns, picked):
        read = self.notes(notes).unflatten(2, (PATCHES, PATCHES)).permute(0, 1, 4, 2, 3)
        x = torch.cat([self.tokens(r, t["points"][:-1, picked], turn, t["shifts"][:-1], t["size"][:-1], camera_path(c)) for r, t, turn, c in zip(read, truths, turns, cameras)])
        x = torch.cat([self.body.expand(len(x), FRAMES, 1, -1), x], 2) + self.frame
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in self.blocks:
                x = block(x)
        by = turn_from_6d(self.correct(x[:, :, 0].float())).split([len(turn) for turn in turns])
        return [turned_since_start(b @ turn) @ turn[:, :1] for b, turn in zip(by, turns)]


def as_ours(truth, ball):
    bodies = len(truth["points"]) - 1
    draw = lambda *shape: torch.randn(*shape, device="cuda") * 0.5 ** 0.5
    side, along = (draw(bodies, 1, n) + draw(bodies, FRAMES, n) for n in (3, 1))
    shifts, points = truth["shifts"].clone(), truth["points"].clone()
    away = shifts[:bodies].norm(dim=-1, keepdim=True)
    shifts[:bodies] = shifts[:bodies] * (1 + DISTANCE_OFF * along) + away * SIDE_OFF * side
    if ball:
        points[:bodies] = F.normalize(points[:bodies], dim=-1) * points[:bodies].norm(dim=-1).mean(-1)[:, None, None]
    return truth | dict(shifts=shifts, points=points)


def never_turning(truths):
    return [t["turns"][:-1, :1].expand(-1, FRAMES, -1, -1) for t in truths]


@torch.no_grad()
def landed_check(batches):
    right = []
    for batch in batches:
        _, cameras, truths = on_gpu(*batch)
        for numbers, t in zip(cameras, truths):
            groups = torch.arange(len(t["points"]) - 1, device="cuda")
            at, _, front, inside = landing(t["points"][:-1, :LOOK_POINTS], t["turns"][:-1], t["shifts"][:-1], camera_path(numbers))
            cell = ((at + 1) / 2 * MASK).long().clamp(0, MASK - 1)
            mask = true_masks(t, groups)
            hit = mask[groups[:, None, None], torch.arange(FRAMES, device="cuda")[:, None], cell[..., 1], cell[..., 0]]
            kept = inside[..., 0] & (front[..., 0] > 0) & (mask.sum((-1, -2)) >= 8)[..., None]
            right.append(hit[kept].float().mean().item())
    print(f"true points facing the camera land on their own body's true mask: {np.mean(right):.3f}, worst clip {min(right):.3f}", flush=True)


@torch.no_grad()
def scored(model, batches, blind, given):
    found = [[] for _ in range(ROUNDS)]
    for batch in batches:
        (notes,), cameras, truths = given(*on_gpu(*batch))
        turns = never_turning(truths)
        for kept in found:
            turns = model(notes.float() * (not blind), cameras, truths, turns, torch.arange(LOOK_POINTS, device="cuda"))
            for made, t in zip(turns, truths):
                groups = torch.arange(len(made), device="cuda")
                kept.append({k: v.item() for k, v in far_turns(Pose(None, made, None), t, groups).items()})
    total = lambda clips, k: sum(c[k] for c in clips) / sum(c["far_pairs"] for c in clips)
    return " ".join(f"round{i + 1} {total(clips, 'far_turning'):.1f}" for i, clips in enumerate(found)) + f" never_turning {total(found[0], 'far_never_turning'):.1f}"


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--train", nargs="+", default=["genpoint3d/inputs/train1462.txt"])
    args.add_argument("--val", nargs="+", default=["genpoint3d/inputs/val20.txt"])
    args.add_argument("--steps", type=int, required=True)
    args.add_argument("--every", type=int, default=500)
    args.add_argument("--batch", type=int, default=4)
    args.add_argument("--workers", type=int, default=4)
    args.add_argument("--blind", action="store_true")
    args.add_argument("--wrong_place", action="store_true")
    args.add_argument("--ball", action="store_true")
    args.add_argument("--out", type=Path)
    args = args.parse_args()
    given = lambda notes, cameras, truths: (notes, cameras, [as_ours(t, args.ball) for t in truths] if args.wrong_place else truths)
    torch.manual_seed(0)
    names = listed(args.train)
    read = lambda some: list(DataLoader(ClipsInMetres(some, shaped=False), args.batch, collate_fn=together))
    parts = dict(train=read(names[:20]), val=read(listed(args.val)))
    landed_check(parts["val"])
    model = LookWhere().cuda()
    learns = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0)
    rate = torch.optim.lr_scheduler.LambdaLR(learns, lambda step: rate_share(step, args.steps))
    loader = DataLoader(ClipsInMetres(names, shaped=False), args.batch, sampler=shuffled_forever(len(names)), num_workers=args.workers, worker_init_fn=meshes_freed_early, collate_fn=together)
    began = time.time()
    for step, batch in zip(range(1, args.steps + 1), loader):
        (notes,), cameras, truths = given(*on_gpu(*batch))
        true = torch.cat([t["turns"][:-1] for t in truths])
        turns, picked, off = never_turning(truths), torch.randperm(4096, device="cuda")[:LOOK_POINTS], []
        learns.zero_grad()
        for _ in range(ROUNDS):
            made = model(notes.float() * (not args.blind), cameras, truths, turns, picked)
            off.append(turning_error(torch.cat(made), true).mean())
            off[-1].backward()
            turns = [m.detach() for m in made]
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        learns.step()
        rate.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step} turning " + " ".join(f"{o.item():.3f}" for o in off) + f" {time.time() - began:.0f}s {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)
        if step % args.every == 0:
            for part, batches in parts.items():
                print(f"score step {step} {part} {'blind ' if args.blind else ''}{scored(model, batches, args.blind, given)}", flush=True)
            if args.out:
                torch.save(model.state_dict(), args.out)
