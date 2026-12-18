# stage 2: the correct, a net that picks one of the refined pose guesses when the drawn object looks wrong
import argparse
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from genpoint3d.evaluate.score import transform
from genpoint3d.model.fourd.data import MOVI, movi_clips
from genpoint3d.model.fourd.flows import SavedFlows
from genpoint3d.model.fourd.parts import CropFeatures
from genpoint3d.model.fourd.stage1 import MIN_POINTS, body_pairs, body_poses, interior, load_looker, load_picker, matches, observed, view_of

FEATURES = 16
SOFTNESS = 0.05
HISTORY = 4
LOOKS = 8
MAX_GAP = 8
RELAXED = 0.05


GROUPS = {"depth": (0, 1), "flow": (2, 3, 4, 5), "render": (6, 7), "motion": (8, 9, 10, 11), "counts": (12, 13, 14), "colour": (15,)}


class Picker(nn.Module):
    def __init__(self, width=64, dropped=()):
        super().__init__()
        keep = torch.ones(FEATURES)
        keep[[i for g in dropped for i in GROUPS[g]]] = 0
        self.register_buffer("keep", keep)
        self.score = nn.Sequential(nn.Linear(2 * FEATURES, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, features):
        features = features * self.keep
        relative = features - features.min(1, keepdim=True).values
        return self.score(torch.cat([features, relative], -1))[..., 0]


def six(R):
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def rotation(sixd):
    a, b = sixd[..., 0::2], sixd[..., 1::2]
    x = nn.functional.normalize(a, dim=-1)
    y = nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


class Looker(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HISTORY * 10 + 1, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, LOOKS * 9))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.cat([torch.tensor([1.0, 0, 0, 1, 0, 0]), torch.zeros(3)]).repeat(LOOKS) + 0.3 * torch.randn(LOOKS * 9))

    def forward(self, history):
        out = self.net(history).reshape(*history.shape[:-1], LOOKS, 9)
        return rotation(out[..., :6]), out[..., 6:]


def look_inputs(turns, centres, offsets, gap):
    last_turn, last_centre = turns[..., -1:, :, :], centres[..., -1:, :]
    relative = turns @ last_turn.transpose(-1, -2)
    return torch.cat([torch.cat([six(relative), centres - last_centre, offsets[..., None] / MAX_GAP], -1).flatten(-2), gap[..., None] / MAX_GAP], -1)


def look_examples(names, count):
    rng = np.random.default_rng(0)
    turns, centres, offsets, gaps, targets, points = [], [], [], [], [], []
    for name in names:
        poses, surface = np.load(MOVI / f"{name}.poses.npy").astype(np.float64), np.load(MOVI / f"{name}.surface.npy").astype(np.float64)
        T = poses.shape[1]
        for b in range(len(poses)):
            mean = surface[b].mean(0)
            radius = np.linalg.norm(surface[b] - mean, axis=1).max()
            centre = (poses[b, :, :3, :3] @ mean + poses[b, :, :3, 3]) / radius
            for _ in range(count):
                gap = int(rng.integers(1, MAX_GAP + 1))
                last = int(rng.integers(HISTORY, T - gap))
                frames = np.sort(np.append(last - rng.choice(np.arange(1, min(last, MAX_GAP) + 1), HISTORY - 1, replace=False), last))
                turns.append(poses[b, frames, :3, :3]); centres.append(centre[frames]); offsets.append(last - frames); gaps.append(gap)
                targets.append(np.concatenate([poses[b, last + gap, :3, :3] @ poses[b, last, :3, :3].T, (centre[last + gap] - centre[last])[:, None]], 1))
                points.append((surface[b][rng.choice(len(surface[b]), 64)] - mean) @ poses[b, last, :3, :3].T / radius)
    f = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return f(turns), f(centres), f(offsets), f(gaps), f(targets), f(points)


def train_looker(names, steps, out):
    turns, centres, offsets, gaps, targets, points = look_examples(names, 20)
    model = Looker()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    true_points = torch.einsum("bij,bnj->bni", targets[..., :3], points) + targets[:, None, :, 3]
    for step in range(steps + 1):
        batch = torch.randint(len(turns), (1024,))
        noisy = turns[batch] @ rotation(six(torch.eye(3)).expand(len(batch), HISTORY, 6) + 0.03 * torch.randn(len(batch), HISTORY, 6))
        R, shift = model(look_inputs(noisy, centres[batch] + 0.03 * torch.randn(len(batch), HISTORY, 3), offsets[batch], gaps[batch]))
        guessed = torch.einsum("bkij,bnj->bkni", R, points[batch]) + shift[:, :, None]
        error = (guessed - true_points[batch, None]).norm(dim=-1).mean(-1)
        best = error.argmin(1)
        weight = torch.full_like(error, RELAXED / (LOOKS - 1)).scatter(1, best[:, None], 1 - RELAXED)
        loss = (weight * error).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (steps // 5) == 0:
            print(step, round(float(loss), 4), "best of looks", round(float(error.min(1).values.mean()), 4), "keep still", round(float((points[batch] - true_points[batch]).norm(dim=-1).mean()), 4), flush=True)
    torch.save(model.state_dict(), out)


def movi_clip(name):
    saved = np.load(MOVI / f"{name}.camera.npz")
    frames = np.load(MOVI / f"{name}.npy")
    cell = frames.shape[1] // np.load(MOVI / f"{name}.depth.npy", mmap_mode="r").shape[1]
    K = saved["intrinsics"][0].astype(np.float64).copy()
    K[:2] *= frames.shape[1] / saved["hw"][0]
    depth = np.load(MOVI / f"{name}.depth.npy").astype(np.float64).repeat(cell, 1).repeat(cell, 2)
    clip = SimpleNamespace(name=name, frames=frames, depth=depth, intrinsics=K, world_to_cam=saved["extrinsics"].astype(np.float64))
    return (clip, np.load(MOVI / f"{name}.labels.npy"), np.load(MOVI / f"{name}.surface.npy").astype(np.float64),
            np.load(MOVI / f"{name}.surface_rgb.npy"), np.load(MOVI / f"{name}.poses.npy").astype(np.float64))


def dumped(job):
    name, reference, picker_path, looker_path, out = job
    torch.set_num_threads(1)
    clip, raw_labels, surface, colours, true = movi_clip(name)
    labels = interior(raw_labels)
    flows = SavedFlows(MOVI / f"{name}.flows384all.npz")
    picker = load_picker(picker_path) if picker_path else None
    looker = load_looker(looker_path) if looker_path else None
    crops = CropFeatures(MOVI / name)
    T = len(clip.frames)
    rows = []
    for b in range(1, len(true) + 1):
        seen_at = [t for t in range(T - 1) if len(observed(b, t, labels, clip)) >= MIN_POINTS]
        if not seen_at:
            continue
        anchor = seen_at[0]
        shape = transform(surface[b - 1], true[b - 1, anchor])
        motions = true[b - 1] @ np.linalg.inv(true[b - 1, anchor])
        log = []
        body_poses(anchor, T, reference, body_pairs(b, anchor, T, flows, labels, clip, 1.0), shape, motions,
                   lambda a, t, b=b: matches(b, a, t, *flows[(a, t)], labels, clip, 1.0),
                   lambda t, b=b: view_of(clip, raw_labels, b, t), picker, log, colours[b - 1], looker, lambda t, b=b: crops(b, t))
        rows += [(b, t, f, e) for t, f, e in log]
    np.savez(out / f"{name}.npz", where=np.array([(b, t) for b, t, _, _ in rows]).reshape(-1, 2),
             features=np.stack([f for *_, f, _ in rows]), errors=np.stack([e for *_, e in rows]))
    return name, len(rows)


def dump(names, reference, picker_path, looker_path, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with Pool(workers) as pool:
        for name, n in pool.imap_unordered(dumped, [(name, reference, picker_path, looker_path, out) for name in names if not (out / f"{name}.npz").exists()]):
            print(name, n, "body-frames", f"{time.time() - start:.0f}s", flush=True)


def loaded(folders, clips):
    files = [f for folder in folders for f in sorted(folder.glob("*.npz"))[:clips]]
    return (torch.from_numpy(np.concatenate([np.load(f)["features"] for f in files])),
            torch.from_numpy(np.concatenate([np.load(f)["errors"] for f in files])).float())


def pick_report(model, features, errors):
    with torch.no_grad():
        chosen = model(features).argmax(1)
    regret = errors.gather(1, chosen[:, None])[:, 0] - errors.min(1).values
    return {"regret": round(float(regret.mean()), 4), "within_0.05": round(float((regret < 0.05).float().mean()), 3)}


def train(folders, steps, out, clips, dropped):
    features, errors = loaded(folders, clips)
    model = Picker(dropped=dropped)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    target = torch.softmax(-errors / SOFTNESS, 1)
    for step in range(steps + 1):
        batch = torch.randint(len(features), (min(512, len(features)),))
        loss = -(target[batch] * torch.log_softmax(model(features[batch]), 1)).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (steps // 5) == 0:
            print(step, round(float(loss), 4), pick_report(model, features, errors), flush=True)
    torch.save(model.state_dict(), out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("dump", "train", "look"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", type=int, default=30)
    p.add_argument("--reference", default="multistart_oracle")
    p.add_argument("--picker", type=Path)
    p.add_argument("--looker", type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--dumps", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--drop", nargs="*", default=(), choices=tuple(GROUPS))
    args = p.parse_args()
    if args.action == "dump":
        names = [n for n in movi_clips() if (MOVI / f"{n}.flows384all.npz").exists()][: args.clips]
        dump(names, args.reference, args.picker, args.looker, args.out, args.workers)
    elif args.action == "look":
        train_looker(movi_clips()[-args.clips:], args.steps, args.out)
    else:
        train(args.dumps, args.steps, args.out, args.clips, args.drop)


if __name__ == "__main__":
    main()
