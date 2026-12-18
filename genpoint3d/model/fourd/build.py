# stage 3's build box: each object's cube (TRELLIS.2's 64³ cells, 32 shape and 32 colour numbers each) from the frames seen so far: depth and colour fused into the cube's cells, then completed by a small network that learned what objects look like
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.data.clips import load, split
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips

CUBES = Path.home() / "scratch" / "cache" / "gso_cubes"
LOOKS = Path.home() / "scratch" / "cache" / "build_looks"
GRID, TOKENS = 64, 16
PATCH = GRID // TOKENS
LATENT = 64
EVIDENCE = 6
TRUNCATION = 3.0
MIN_CELLS = 8
POS_WEIGHT = 5.0
BATCH = 8
VAL_PREFIXES = (1, 6, 24)


class Clip:
    def __init__(self, name, data):
        self.name = name
        if name.startswith("f"):
            camera = np.load(MOVI / f"{name}.camera.npz")
            self.rgb, self.depth = np.load(MOVI / f"{name}.npy", mmap_mode="r"), np.load(MOVI / f"{name}.depth384.npy", mmap_mode="r")
            H, W = camera["hw"]
            self.K = camera["intrinsics"] * np.array([[self.rgb.shape[2] / W], [self.rgb.shape[1] / H], [1.0]])
            self.in_cam = camera["extrinsics"][None].astype(np.float64) @ np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
            folder = MOVI
        else:
            clip, _ = load(Path(data) / "kubric" / name, "true", "tracking")
            self.rgb, self.depth = clip.frames, clip.depth
            self.K = np.repeat(clip.intrinsics[None], len(clip.frames), 0)
            self.in_cam = clip.world_to_cam[None] @ np.linalg.inv(clip.world_to_cam[0]) @ np.load(KUBRIC_VAL / f"{name}.poses.npy").astype(np.float64)
            folder = KUBRIC_VAL
        self.labels = np.load(folder / f"{name}.labels.npy")
        meshes = np.load(folder / f"{name}.meshes.npz")
        self.assets, self.scales, self.turns = [str(a) for a in meshes["asset"]], meshes["scale"].astype(np.float64), meshes["turn"].astype(np.float64)
        self.looks, self.cells = looks(folder, name, self.labels, len(self.assets))

    def first_seen(self, b):
        shown = np.flatnonzero(self.cells[b] >= MIN_CELLS)
        return int(shown[0]) if len(shown) else None


def looks(folder, name, labels, bodies):
    path = LOOKS / f"{name}.npz"
    if not path.exists():
        features = np.load(folder / f"{name}.pi4motion384.npy", mmap_mode="r")
        step = labels.shape[1] // features.shape[1]
        small = labels[:, step // 2::step, step // 2::step]
        mean, cells = np.zeros((bodies, len(labels), features.shape[-1]), np.float16), np.zeros((bodies, len(labels)), np.int32)
        for t in range(len(labels)):
            frame = np.asarray(features[t], np.float32)
            for b in range(bodies):
                mine = small[t] == b + 1
                cells[b, t] = (labels[t] == b + 1).sum()
                if mine.any():
                    mean[b, t] = frame[mine].mean(0)
        LOOKS.mkdir(parents=True, exist_ok=True)
        unfinished = LOOKS / f".{name}.npz"
        with open(unfinished, "wb") as f:
            np.savez(f, mean=mean, cells=cells)
        unfinished.rename(path)
    saved = np.load(path)
    return saved["mean"], saved["cells"]


def cube(asset):
    saved = np.load(CUBES / f"{asset}.npz")
    return {"coords": saved["coords"], "latents": np.concatenate([saved["shape"], saved["colour"]], 1).astype(np.float16), "center": saved["center"], "scale": saved["scale"]}


CENTRES = (torch.stack(torch.meshgrid(*[torch.arange(GRID)] * 3, indexing="ij"), -1).reshape(-1, 3).float() + 0.5) / GRID - 0.5


def fused(clip, b, frames, box):
    centre, scale = box
    local = (CENTRES.double() / scale + torch.from_numpy(centre)) * clip.scales[b] @ torch.from_numpy(clip.turns[b]).T
    tau = TRUNCATION * clip.scales[b] / scale / GRID
    poses = torch.from_numpy(clip.in_cam[b, frames]).float().cuda()
    cam = (poses[:, :3, :3] @ local.float().cuda().T + poses[:, :3, 3:]).transpose(1, 2)
    K = torch.from_numpy(clip.K[frames]).float().cuda()
    z = cam[..., 2]
    u = K[:, None, 0, 0] * cam[..., 0] / z + K[:, None, 0, 2]
    v = K[:, None, 1, 1] * cam[..., 1] / z + K[:, None, 1, 2]
    depth = torch.from_numpy(np.asarray(clip.depth[frames], np.float32)).cuda()
    H, W = depth.shape[1:]
    inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui, vi = u.long().clamp(0, W - 1), v.long().clamp(0, H - 1)
    seen = torch.arange(len(frames), device="cuda")[:, None]
    d = depth[seen, vi, ui]
    labels = torch.from_numpy(clip.labels[frames]).cuda()
    mine = labels[seen, vi * labels.shape[1] // H, ui * labels.shape[2] // W] == b + 1
    gap = d - z
    valid = inside & (d > 0) & ((gap > tau) | (mine & (gap > -tau)))
    surface = valid & mine & (gap.abs() < tau)
    colour = torch.from_numpy(np.asarray(clip.rgb[frames])).cuda()[seen, vi, ui].float() / 255
    weight, near = valid.sum(0).float(), surface.sum(0).float()
    signed = ((gap / tau).clamp(-1, 1) * valid).sum(0) / weight.clamp(min=1)
    painted = (colour * surface[..., None]).sum(0) / near.clamp(min=1)[:, None]
    grid = torch.cat([signed[:, None], torch.log1p(weight)[:, None], painted, (near > 0).float()[:, None]], 1)
    return grid.T.reshape(EVIDENCE, GRID, GRID, GRID)


def look(clip, b, frames):
    counts = torch.from_numpy(clip.cells[b, frames]).float()
    return (torch.from_numpy(clip.looks[b, frames].astype(np.float32)) * counts[:, None]).sum(0) / counts.sum().clamp(min=1)


class Build(nn.Module):
    def __init__(self, width=256, layers=6, heads=8):
        super().__init__()
        self.down = nn.Sequential(nn.Conv3d(EVIDENCE, 32, 3, padding=1), nn.GELU(), nn.Conv3d(32, 64, 2, stride=2), nn.GELU(), nn.Conv3d(64, width, 2, stride=2))
        self.where = nn.Parameter(torch.randn(1, TOKENS ** 3, width) * 0.02)
        self.look = nn.Linear(1024, width)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers)
        self.out = nn.Linear(width, PATCH ** 3 * (1 + LATENT))

    def forward(self, evidence, look):
        x = self.down(evidence).flatten(2).transpose(1, 2) + self.where
        x = self.blocks(torch.cat([self.look(look)[:, None], x], 1))[:, 1:]
        y = self.out(x).view(len(x), TOKENS, TOKENS, TOKENS, PATCH, PATCH, PATCH, 1 + LATENT)
        y = y.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(len(x), 1 + LATENT, GRID, GRID, GRID)
        return y[:, 0], y[:, 1:]


class Targets:
    def __init__(self, assets):
        self.cubes = {a: cube(a) for a in assets}
        count = sum(len(c["latents"]) for c in self.cubes.values())
        self.mean = sum(c["latents"].astype(np.float64).sum(0) for c in self.cubes.values()) / count
        self.std = np.sqrt(sum(((c["latents"] - self.mean) ** 2).sum(0) for c in self.cubes.values()) / count).astype(np.float32)
        self.mean = self.mean.astype(np.float32)

    def box(self, asset):
        return self.cubes[asset]["center"], float(self.cubes[asset]["scale"])

    def dense(self, assets):
        filled = torch.zeros(len(assets), GRID, GRID, GRID, device="cuda")
        index, latents = [], []
        for i, a in enumerate(assets):
            c = self.cubes[a]
            coords = torch.from_numpy(c["coords"].astype(np.int64)).cuda()
            filled[i, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
            index.append(torch.cat([torch.full((len(coords), 1), i, device="cuda"), coords], 1))
            latents.append((torch.from_numpy(c["latents"]).cuda().float() - torch.from_numpy(self.mean).cuda()) / torch.from_numpy(self.std).cuda())
        return filled, torch.cat(index), torch.cat(latents)


def inputs(chosen, targets):
    evidence = torch.stack([fused(c, b, frames, targets.box(c.assets[b])) for c, b, frames in chosen])
    looks = torch.stack([look(c, b, frames) for c, b, frames in chosen]).cuda()
    return evidence, looks


def losses(model, chosen, targets):
    evidence, looks = inputs(chosen, targets)
    filled, index, wanted = targets.dense([c.assets[b] for c, b, _ in chosen])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        occupancy, latents = model(evidence, looks)
    occupancy = occupancy.float()
    bce = F.binary_cross_entropy_with_logits(occupancy, filled, pos_weight=torch.tensor(POS_WEIGHT, device="cuda"))
    p = occupancy.sigmoid()
    dice = 1 - (2 * (p * filled).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + filled.sum((1, 2, 3)) + 1)
    got = latents.float().permute(0, 2, 3, 4, 1)[index[:, 0], index[:, 1], index[:, 2], index[:, 3]]
    return bce + dice.mean() + (got - wanted).abs().mean(), occupancy, filled


def objects(clips, assets):
    return [(c, b) for c in clips for b in range(len(c.assets)) if c.assets[b] in assets and c.first_seen(b) is not None]


def prefix(clip, b, k):
    first = clip.first_seen(b)
    return list(range(first, min(first + k, len(clip.labels))))


def drawn(every, count, rng):
    chosen = []
    for i in rng.integers(len(every), size=count):
        c, b = every[i]
        chosen.append((c, b, prefix(c, b, int(rng.integers(1, len(c.labels) + 1)))))
    return chosen


@torch.no_grad()
def checked(model, val, targets):
    result = {}
    for k in VAL_PREFIXES:
        ious, loss = [], []
        for i in range(0, len(val), BATCH):
            chosen = [(c, b, prefix(c, b, k)) for c, b in val[i:i + BATCH]]
            each, occupancy, filled = losses(model, chosen, targets)
            made = occupancy > 0
            ious += ((made & (filled > 0)).sum((1, 2, 3)) / (made | (filled > 0)).sum((1, 2, 3)).clamp(min=1)).tolist()
            loss.append(each.item())
        result[k] = (float(np.mean(ious)), float(np.mean(loss)))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--train", nargs="+", help="default: every MOVi clip")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    val_clips = [Clip(Path(c).name, args.data) for c in split(args.data, "val") if (KUBRIC_VAL / f"{Path(c).name}.meshes.npz").exists()]
    train_clips = [Clip(n, args.data) for n in (args.train or movi_clips())]
    have = {p.stem for p in CUBES.glob("*.npz")}
    val_assets = {a for c in val_clips for a in c.assets}
    train, val = objects(train_clips, have - val_assets), objects(val_clips, have)
    if args.train:
        val = objects(train_clips, have)
    targets = Targets({c.assets[b] for c, b in train + val})
    model = Build().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    print(f"{len(train)} train objects ({len(train_clips)} clips), {len(val)} val objects, {sum(x.numel() for x in model.parameters()) / 1e6:.1f}M weights", flush=True)
    rng, seen, began, best = np.random.default_rng(0), [], time.time(), -1.0
    for step in range(1, args.steps + 1):
        each, _, _ = losses(model, drawn(train, BATCH, rng), targets)
        optimiser.zero_grad()
        each.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        seen.append(each.item())
        if step % args.every == 0:
            model.eval()
            result = checked(model, val, targets)
            model.train()
            print(f"step {step} ({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB) train loss {np.mean(seen):.4f}; val IoU / loss by frames seen: "
                  + ", ".join(f"{k}: {iou:.3f} / {loss:.3f}" for k, (iou, loss) in result.items()), flush=True)
            seen = []
            score = np.mean([iou for iou, _ in result.values()])
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "mean": targets.mean, "std": targets.std, "step": step}, args.out / "build_best.pt")


if __name__ == "__main__":
    main()
