# stage 1's predict box: each object's next rigid move from its points and last two poses, each point feeling the nearest other surfaces and the floor (RiCo), the objects mixed, a learned fix to constant speed (RigidFormer's form: anchors moved, then Kabsch)
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from genpoint3d.week14.train.tools.kabsch import kabsch

POINTS = 128
WIDTH = 256
LAYERS = 4
OFFSET = 0.1
NEIGHBOURS = 4
CANDIDATES = 32
REACH = 0.1
FELT = 8 * (NEIGHBOURS + 1)
MOTION = Path.home() / "scratch" / "cache" / "movi_motion"


def corners(surface):
    low, high = surface.amin(-2), surface.amax(-2)
    pick = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], dtype=surface.dtype, device=surface.device)
    return low[..., None, :] + pick * (high - low)[..., None, :]


def moved(poses, points):
    return torch.einsum("...ij,...nj->...ni", poses[..., :3, :3], points) + poses[..., None, :3, 3]


def felt(x_now, x_before, present):
    B, O, N = x_now.shape[:3]
    here, motion = x_now.flatten(1, 2), (x_now - x_before).flatten(1, 2)
    there, there_motion = x_now[:, :, :CANDIDATES].flatten(1, 2), (x_now - x_before)[:, :, :CANDIDATES].flatten(1, 2)
    owner = torch.arange(O, device=x_now.device)
    with torch.no_grad():
        gap = torch.cdist(here, there)
        gap = gap.masked_fill(owner.repeat_interleave(N)[:, None] == owner.repeat_interleave(CANDIDATES)[None, :], float("inf"))
        gap = gap.masked_fill(~present.repeat_interleave(CANDIDATES, 1)[:, None, :], float("inf"))
        near = gap.topk(NEIGHBOURS, -1, largest=False).indices
    pick = lambda x: torch.gather(x[:, None].expand(-1, O * N, -1, -1), 2, near[..., None].expand(-1, -1, -1, 3))
    toward = pick(there) - here[:, :, None]
    floor = torch.zeros_like(here[:, :, None])
    floor[..., 2] = -here[:, :, None, 2]
    toward = torch.cat([toward, floor], 2)
    closing = torch.cat([pick(there_motion) - motion[:, :, None], -motion[:, :, None]], 2)
    distance = toward.norm(dim=-1, keepdim=True)
    within = (distance < REACH).float()
    each = torch.cat([toward / distance.clamp(min=1e-6), distance / REACH, closing, torch.ones_like(distance)], -1) * within
    return each.flatten(-2).view(B, O, N, FELT)


def constant_speed(before, now):
    return now @ torch.linalg.inv(before) @ now


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(7 + FELT, 128), nn.GELU(), nn.Linear(128, WIDTH))
        self.token = nn.Linear(WIDTH + 7 + 48, WIDTH)
        self.mix = nn.TransformerEncoder(nn.TransformerEncoderLayer(WIDTH, 8, 4 * WIDTH, 0.0, "gelu", batch_first=True, norm_first=True), LAYERS)
        self.out = nn.Linear(WIDTH, 24)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, before, now, surface, present):
        x_now, x_before = moved(now, surface), moved(before, surface)
        centre = x_now.mean(-2)
        middle = (centre * present[..., None]).sum(1, keepdim=True) / present.sum(1, keepdim=True)[..., None].clamp(min=1)
        middle[..., 2] = 0
        per_point = torch.cat([x_now - centre[..., None, :], x_now[..., 2:], x_now - x_before, felt(x_now, x_before, present)], -1)
        pooled = self.points(per_point).amax(-2)
        step = centre - x_before.mean(-2)
        anchors = corners(surface)
        a_now, a_before = moved(now, anchors), moved(before, anchors)
        tokens = self.token(torch.cat([pooled, centre - middle, step, centre[..., 2:], (a_now - centre[..., None, :]).flatten(-2), (a_now - a_before).flatten(-2)], -1))
        mixed = self.mix(tokens, src_key_padding_mask=~present)
        coasting = constant_speed(before, now)
        target = moved(coasting, anchors) + OFFSET * self.out(mixed).view(*mixed.shape[:2], 8, 3)
        R, ms, md, _ = kabsch(torch.ones(anchors.shape[:-1], device=anchors.device), anchors, target)
        pose = torch.eye(4, device=now.device).expand(*now.shape[:2], 4, 4).clone()
        pose[..., :3, :3] = R
        pose[..., :3, 3] = md - torch.einsum("...ij,...j->...i", R, ms)
        return pose, target


def jittered(poses, rng, noise_m, noise_deg):
    shape, T = poses.shape[:-2], poses.shape[-3]
    walk = lambda sigma: torch.from_numpy(rng.normal(0, sigma, (*shape, 3)).cumsum(-2) / np.sqrt(np.arange(1, T + 1))[:, None]).float()
    turn = torch.eye(4).repeat(*shape, 1, 1)
    turn[..., :3, :3] = torch.from_numpy(Rotation.from_rotvec(walk(np.radians(noise_deg)).reshape(-1, 3).numpy()).as_matrix()).float().view(*shape, 3, 3)
    out = poses @ turn
    out[..., :3, 3] += walk(noise_m)
    return out


def yawed(poses, rng):
    a = rng.uniform(0, 2 * np.pi)
    turn = torch.eye(4)
    turn[:2, :2] = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return turn @ poses


def clips(names):
    out = []
    for name in names:
        d = np.load(MOTION / f"{name}.npz")
        surface = d["surface"]
        pick = np.random.default_rng(0).choice(surface.shape[1], POINTS, replace=False)
        out.append((torch.from_numpy(d["poses"]).float(), torch.from_numpy(surface[:, pick]).float()))
    return out


def batch(data, size, rollout, rng):
    chosen = [data[i] for i in rng.integers(len(data), size=size)]
    O = max(p.shape[0] for p, _ in chosen)
    T = chosen[0][0].shape[1]
    start = int(rng.integers(0, T - rollout - 1))
    poses = torch.eye(4).repeat(size, O, T, 1, 1)
    surface = chosen[0][1][:1].repeat(size, O, 1, 1)
    present = torch.zeros(size, O, dtype=torch.bool)
    for i, (p, s) in enumerate(chosen):
        poses[i, : len(p)] = yawed(p, rng)
        surface[i, : len(s)] = s
        present[i, : len(p)] = True
    return poses[:, :, start : start + rollout + 2].cuda(), surface.cuda(), present.cuda()


def rollout_loss(model, poses, surface, present, rng, noise_m, noise_deg):
    rollout = poses.shape[2] - 2
    seen = jittered(poses[:, :, :2].cpu(), rng, noise_m, noise_deg).cuda()
    before, now = seen[:, :, 0], seen[:, :, 1]
    loss = 0
    for k in range(rollout):
        pose, anchors = model(before, now, surface, present)
        true = poses[:, :, k + 2]
        gap = F.smooth_l1_loss(moved(pose, surface), moved(true, surface), beta=0.01, reduction="none").mean((-1, -2))
        gap_anchors = F.smooth_l1_loss(anchors, moved(true, corners(surface)), beta=0.01, reduction="none").mean((-1, -2))
        loss = loss + ((gap + gap_anchors) * present).sum() / present.sum()
        before, now = now, pose
    return loss / rollout


def errors(model, data, steps):
    rows = {"constant speed": [], "learned": []}
    model.eval()
    with torch.no_grad():
        for poses, surface in data:
            poses, surface = poses[None].cuda(), surface[None].cuda()
            present = torch.ones(poses.shape[:2], dtype=torch.bool, device="cuda")
            T = poses.shape[2]
            for start in range(T - steps - 1):
                learned = (poses[:, :, start], poses[:, :, start + 1])
                coasted = learned
                for k in range(steps):
                    learned = (learned[1], model(*learned, surface, present)[0])
                    coasted = (coasted[1], constant_speed(*coasted))
                true = moved(poses[:, :, start + steps + 1], surface)
                moving = (moved(poses[:, :, start + steps + 1], surface) - moved(poses[:, :, start + 1], surface)).norm(dim=-1).mean(-1) > 0.01
                for name, (_, pose) in (("constant speed", coasted), ("learned", learned)):
                    rows[name].append((moved(pose, surface) - true).norm(dim=-1).mean(-1)[moving].cpu())
    model.train()
    return {k: round(float(torch.cat(v).mean()), 4) for k, v in rows.items()}


def train(train_names, val_names, steps, out, size, rollout, noise_m, noise_deg):
    data, val = clips(train_names), clips(val_names)
    model = Predict().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 1e-5)
    rng = np.random.default_rng(0)
    start = time.time()
    for step in range(steps + 1):
        loss = rollout_loss(model, *batch(data, size, rollout, rng), rng, noise_m, noise_deg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 100:
            print(f"{(time.time() - start) / step:.3f} s a step", flush=True)
        if step % (steps // 10) == 0:
            print(step, round(float(loss), 4), "1 step", errors(model, val, 1), "6 steps", errors(model, val, 6), flush=True)
            torch.save(model.state_dict(), out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rollout", type=int, default=4, help="steps played on its own outputs in training")
    p.add_argument("--noise-m", type=float, default=0.01, help="random-walk noise on the input poses, metres")
    p.add_argument("--noise-deg", type=float, default=1.0)
    args = p.parse_args()
    names = sorted(f.stem for f in MOTION.glob("*.npz"))
    train([n for n in names if n.startswith("f")], [n for n in names if n.startswith("v")][: args.val], args.steps, args.out, args.batch, args.rollout, args.noise_m, args.noise_deg)


if __name__ == "__main__":
    main()
