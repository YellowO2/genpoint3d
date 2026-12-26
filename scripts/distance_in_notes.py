import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from genpoint3d.model.data import MOVI, listed
from genpoint3d.model.shape_slots import FRAMES, PATCHES, Clips, kept_model, match, patch_masks, to_gpu

RIDGES = [10.0 ** p for p in range(-1, 7)]
HELD_OUT = 8
READ = dict(mask_place_and_area=["where"], motion=["motion", "where"])


class ClipsWithEyes(Clips):
    def __getitem__(self, i):
        notes, camera, truth = super().__getitem__(i)
        eyes = np.linalg.inv(np.load(MOVI / f"{self.names[i]}.camera.npz")["extrinsics"])[:, :3, 3]
        return self.names[i], notes[0], camera, truth, torch.from_numpy(eyes).float()


@torch.no_grad()
def gathered(names, folder, workers):
    missing = [n for n in names if not (folder / f"{n}.pt").exists()]
    if not missing:
        return
    across = (torch.stack(torch.meshgrid(torch.arange(PATCHES), torch.arange(PATCHES), indexing="xy"), -1).flatten(0, 1).cuda() + 0.5) / PATCHES * 2 - 1
    began = time.time()
    for i, (name, motion, _, truth, eyes) in enumerate(DataLoader(ClipsWithEyes(missing, shaped=False), None, num_workers=workers)):
        truth, eyes = to_gpu(truth), eyes.cuda()
        share = patch_masks(truth)[:-1]
        area = share.sum(-1)
        body, frame = (area > 0).nonzero(as_tuple=True)
        inside = lambda notes: (torch.einsum("gtp,tpc->gtc", share, notes.float()) / area.clamp_min(1e-6)[..., None])[body, frame].half().cpu()
        at = inside(across.expand(FRAMES, -1, -1)).float()
        where = torch.cat([at, at.square(), area[body, frame].log()[:, None].cpu()], -1)
        distance = (truth["shifts"][body, frame] - eyes[frame]).norm(dim=-1).cpu()
        torch.save(dict(motion=inside(motion.cuda()), where=where, distance=distance, body=body.cpu(), frame=frame.cpu()), folder / f"{name}.pt")
        if i % 50 == 4:
            print(f"{i + 1} of {len(missing)} clips, {(time.time() - began) / (i + 1):.2f}s each, {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)


def pooled(names, folder):
    clips = [torch.load(folder / f"{n}.pt") for n in names]
    return {k: torch.cat([c[k] for c in clips]).float() for k in ("motion", "where", "distance")} | dict(clip=torch.cat([torch.full((len(c["distance"]),), i) for i, c in enumerate(clips)]))


def by_clip(values, clip, take):
    return torch.stack([take(values[clip == c]) for c in range(int(clip.max()) + 1)])


def less_its_clip(x, clip):
    total = torch.zeros(int(clip.max()) + 1, x.shape[1]).index_add_(0, clip, x)
    return x - (total / clip.bincount()[:, None])[clip]


def errors(made, rows):
    true, clip = rows["distance"], rows["clip"]
    fitted = made * by_clip(true / made, clip, torch.Tensor.median)[clip]
    per_clip = lambda off: by_clip(off, clip, torch.mean).mean().item()
    return dict(raw_cm=100 * per_clip((made - true).abs()), raw_percent=100 * per_clip((made / true - 1).abs()), scaled_cm=100 * per_clip((fitted - true).abs()), scaled_percent=100 * per_clip((fitted / true - 1).abs()))


def inputs_of(rows, kinds, within):
    x = torch.cat([rows[k] for k in kinds], -1)
    return less_its_clip(x, rows["clip"]) if within else x


def target_of(rows, within):
    y = rows["distance"].log()[:, None]
    return less_its_clip(y, rows["clip"]) if within else y


def ridges(x, y):
    middle, spread, level = x.mean(0), x.std(0) + 1e-6, y.mean(0)
    square, cross = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64), torch.zeros(x.shape[1], 1, dtype=torch.float64)
    for some, wanted in zip(x.split(16384), y.split(16384)):
        z = ((some - middle) / spread).double()
        square, cross = square + z.T @ z, cross + z.T @ (wanted - level).double()
    each = {r: torch.linalg.solve(square + r * torch.eye(len(square), dtype=torch.float64), cross).float() for r in RIDGES}
    return {r: (lambda new, w=w: ((new - middle) / spread) @ w + level) for r, w in each.items()}


def bent_reading(x, y, clip, seed=0):
    torch.manual_seed(seed)
    middle, spread, level, wide = x.mean(0).cuda(), x.std(0).cuda() + 1e-6, y.mean(0).cuda(), y.std().cuda()
    z, wanted, held = (x.cuda() - middle) / spread, (y.cuda() - level) / wide, clip.cuda() % HELD_OUT == 0
    reader = nn.Sequential(nn.Dropout(0.1), nn.Linear(z.shape[1], 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1)).cuda()
    learns = torch.optim.AdamW(reader.parameters(), lr=3e-4, weight_decay=0.1)
    learn_from, best, kept = (~held).nonzero()[:, 0], torch.inf, None
    for step in range(1, 4001):
        some = learn_from[torch.randint(len(learn_from), (1024,), device="cuda")]
        learns.zero_grad()
        (reader(z[some]) - wanted[some]).abs().mean().backward()
        learns.step()
        if step % 200 == 0:
            with torch.no_grad():
                off = (reader.eval()(z[held]) - wanted[held]).abs().mean().item()
            reader.train()
            if off < best:
                best, kept = off, {k: v.clone() for k, v in reader.state_dict().items()}
    reader.load_state_dict(kept)
    reader.eval()
    return lambda new: (reader((new.cuda() - middle) / spread) * wide + level).detach().cpu()


def read_out(train, val, kinds, within):
    x, y, held = inputs_of(train, kinds, within), target_of(train, within), train["clip"] % HELD_OUT == 0
    off = {r: (fit(x[held]) - y[held]).abs().mean().item() for r, fit in ridges(x[~held], y[~held]).items()}
    best = min(off, key=off.get)
    new = inputs_of(val, kinds, within)
    return {f"linear ridge {best:g}": ridges(x, y)[best](new)[:, 0].exp(), "bent": bent_reading(x, y, train["clip"])(new)[:, 0].exp()}


@torch.no_grad()
def model_says(path, names, folder):
    model, made = kept_model(path).eval(), []
    for name, motion, camera, truth, eyes in DataLoader(ClipsWithEyes(names, shaped=False), None):
        truth, rows = to_gpu(truth), torch.load(folder / f"{name}.pt")
        said = model([motion[None].cuda()], camera[None].cuda())[0]
        slots, groups = match(said, truth, False)
        ours = said.shifts[slots][groups.argsort()]
        made.append((ours - eyes.cuda()).norm(dim=-1).cpu()[rows["body"], rows["frame"]])
    return torch.cat(made)


def shown(name, numbers):
    print(f"{name:60s} " + " ".join(f"{k} {v:.1f}" for k, v in numbers.items()), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--train", nargs="+", default=["genpoint3d/inputs/train1462.txt"])
    args.add_argument("--val", nargs="+", default=["genpoint3d/inputs/val20.txt"])
    args.add_argument("--clips", type=int, nargs="+", required=True)
    args.add_argument("--models", type=Path, nargs="*", default=[])
    args.add_argument("--workers", type=int, default=3)
    args.add_argument("--kept", type=Path, required=True)
    args = args.parse_args()
    args.kept.mkdir(parents=True, exist_ok=True)
    names, val_names = listed(args.train), listed(args.val)
    assert not set(names) & set(val_names)
    gathered(val_names + names[:max(args.clips)], args.kept, args.workers)
    val = pooled(val_names, args.kept)
    print(f"{len(val['distance'])} seen body-frames of {len(val_names)} val clips, {val['distance'].mean():.2f} m away on average")
    for path in args.models:
        shown(f"model {path.parent.name}/{path.stem}", errors(model_says(path, val_names, args.kept), val))
    for many in args.clips:
        train = pooled(names[:many], args.kept)
        shown(f"{many} clips, one distance for all", errors(train["distance"].log().mean().exp().expand(len(val["distance"])), val))
        for within in (False, True):
            for kind, kinds in READ.items():
                for how, made in read_out(train, val, kinds, within).items():
                    numbers = errors(made, val)
                    shown(f"{many} clips, {kind}, {how}{', within its clip' if within else ''}", {k: v for k, v in numbers.items() if not within or k.startswith("scaled")})
