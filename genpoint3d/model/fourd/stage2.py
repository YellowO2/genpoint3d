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
from genpoint3d.model.fourd.stage1 import MIN_POINTS, body_pairs, body_poses, interior, load_picker, matches, observed, view_of

FEATURES = 16
SOFTNESS = 0.05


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
    name, reference, picker_path, out = job
    torch.set_num_threads(1)
    clip, raw_labels, surface, colours, true = movi_clip(name)
    labels = interior(raw_labels)
    flows = SavedFlows(MOVI / f"{name}.flows384all.npz")
    picker = load_picker(picker_path) if picker_path else None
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
                   lambda t, b=b: view_of(clip, raw_labels, b, t), picker, log, colours[b - 1])
        rows += [(b, t, f, e) for t, f, e in log]
    np.savez(out / f"{name}.npz", where=np.array([(b, t) for b, t, _, _ in rows]).reshape(-1, 2),
             features=np.stack([f for *_, f, _ in rows]) if rows else np.zeros((0, 26, FEATURES), np.float32),
             errors=np.stack([e for *_, e in rows]) if rows else np.zeros((0, 26)))
    return name, len(rows)


def dump(names, reference, picker_path, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with Pool(workers) as pool:
        for name, n in pool.imap_unordered(dumped, [(name, reference, picker_path, out) for name in names if not (out / f"{name}.npz").exists()]):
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
    p.add_argument("action", choices=("dump", "train"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", type=int, default=30)
    p.add_argument("--reference", default="multistart_oracle")
    p.add_argument("--picker", type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--dumps", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--drop", nargs="*", default=(), choices=tuple(GROUPS))
    args = p.parse_args()
    if args.action == "dump":
        names = [n for n in movi_clips() if (MOVI / f"{n}.flows384all.npz").exists()][: args.clips]
        dump(names, args.reference, args.picker, args.out, args.workers)
    else:
        train(args.dumps, args.steps, args.out, args.clips, args.drop)


if __name__ == "__main__":
    main()
