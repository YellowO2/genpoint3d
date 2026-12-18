# object masks box: object queries read Pi4's motion-decoder features and give one mask per object, in place of a given mask
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

GRID = 32
OUT = 96
QUERIES = 24
WIDTH = 256
LAYERS = 3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VAL = Path.home() / "scratch/cache/kubric_frames384"


def pi4_features(model, rgb):
    from pi4.models.layers import patch_positions
    video = torch.from_numpy(np.asarray(rgb)).permute(0, 3, 1, 2).float().div(255)
    video = F.interpolate(video, size=(GRID * 16, GRID * 16), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    video = ((video - MEAN) / STD).cuda()
    frames = len(video)
    positions = patch_positions(frames, GRID, GRID, video.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = model.encoder(video)
        geometry, initial = model.geometry_decoder(tokens, positions, 1, frames)
        motion = model.motion_decoder(initial, geometry, positions, 1, frames)
    return motion[:, 5:].float().reshape(frames, GRID, GRID, -1).half().cpu().numpy()


def cache(names, folder):
    from pi4 import Pi4
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda().eval()
    for name in names:
        out = folder / f"{name}.pi4motion.npy"
        if not out.exists():
            np.save(out, pi4_features(model, np.load(folder / f"{name}.npy", mmap_mode="r")))
        print(name, flush=True)


class Finder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Linear(channels, WIDTH)
        self.position = nn.Parameter(torch.randn(GRID * GRID, WIDTH) * 0.02)
        self.image = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, WIDTH, 3, padding=1))
        self.pixel = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.GELU(), nn.Conv2d(WIDTH, WIDTH, 1))
        self.queries = nn.Parameter(torch.randn(QUERIES, WIDTH) * 0.02)
        self.layers = nn.ModuleList(nn.TransformerDecoderLayer(WIDTH, 8, 4 * WIDTH, batch_first=True, norm_first=True) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.is_object = nn.Linear(WIDTH, 1)
        self.mask = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, features, rgb):
        tokens = self.project(features.flatten(1, 2)) + self.position
        grid = tokens.transpose(1, 2).reshape(len(tokens), WIDTH, GRID, GRID)
        pixels = self.pixel(F.interpolate(grid, size=(OUT, OUT), mode="bilinear", align_corners=False) + self.image(rgb))
        query = self.queries.expand(len(tokens), -1, -1)
        out = []
        for layer in self.layers:
            query = layer(query, tokens)
            q = self.norm(query)
            out.append((self.is_object(q)[..., 0], torch.einsum("bqc,bchw->bqhw", self.mask(q), pixels)))
        return out


def small_rgb(rgb):
    x = torch.from_numpy(np.asarray(rgb)).permute(0, 3, 1, 2).float().div(255)
    return (F.interpolate(x, size=(OUT, OUT), mode="area") - MEAN) / STD


def targets(labels):
    return [torch.from_numpy(np.stack([l == k for k in np.unique(l) if k > 0 and (l == k).sum() >= 2]) if (l > 0).any() else np.zeros((0, OUT, OUT), bool)).float() for l in labels]


def dice(logits, target):
    p = logits.sigmoid().flatten(1)
    t = target.flatten(1)
    return 1 - (2 * p @ t.T + 1) / (p.sum(1)[:, None] + t.sum(1)[None] + 1)


def matched_loss(is_object, masks, target):
    if len(target) == 0:
        return F.binary_cross_entropy_with_logits(is_object, torch.zeros_like(is_object)) * 0.1
    bce = (F.binary_cross_entropy_with_logits(masks.flatten(1)[:, None].expand(-1, len(target), -1), target.flatten(1)[None].expand(len(masks), -1, -1), reduction="none").mean(2))
    cost = 5 * bce + 5 * dice(masks, target) - 2 * is_object.sigmoid()[:, None]
    q, k = linear_sum_assignment(cost.detach().cpu().numpy())
    label = torch.zeros_like(is_object)
    label[q] = 1
    weight = torch.full_like(is_object, 0.1)
    weight[q] = 1
    return (2 * F.binary_cross_entropy_with_logits(is_object, label, weight=weight)
            + 5 * bce[q, k].mean() + 5 * dice(masks[q], target[k]).diagonal().mean())


def loaded(folder, names):
    features, rgb, labels = [], [], []
    for name in names:
        features.append(np.load(folder / f"{name}.pi4motion.npy", mmap_mode="r"))
        rgb.append(small_rgb(np.load(folder / f"{name}.npy", mmap_mode="r")))
        labels.append(np.load(folder / f"{name}.labels.npy"))
    return features, torch.cat(rgb), np.concatenate(labels)


def picked(features, frames):
    return torch.from_numpy(np.stack([features[f // 24][f % 24] for f in frames.tolist()]))


def found(model, features, rgb):
    with torch.no_grad():
        is_object, masks = model(features.cuda().float(), rgb.cuda())[-1]
    keep = is_object.sigmoid() > 0.5
    scores = torch.where(keep[..., None, None], masks.sigmoid(), torch.zeros_like(masks))
    best = scores.max(1)
    return torch.where(best.values > 0.5, best.indices + 1, 0).cpu().numpy()


def saved_found(folder, names, model_path):
    features, rgb, _ = loaded(folder, names)
    model = Finder(features[0].shape[-1]).cuda()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    for i, name in enumerate(names):
        frames = torch.arange(24 * i, 24 * i + 24)
        np.save(folder / f"{name}.found.npy", found(model, picked(features, frames), rgb[frames]).astype(np.uint8))


def found_share(segments, labels):
    rows = []
    for s, l in zip(segments, labels):
        for k in np.unique(l):
            if k == 0:
                continue
            g = l == k
            iou = max((((s == j) & g).sum() / ((s == j) | g).sum() for j in np.unique(s[g]) if j > 0), default=0.0)
            rows.append((g.sum(), iou))
    rows = np.array(rows)
    report = {"all": float((rows[:, 1] >= 0.5).mean()), "objects": len(rows)}
    for name, lo, hi in (("over 40 cells", 40, 1e9), ("10 to 40 cells", 10, 40), ("under 10 cells", 0, 10)):
        sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        report[name] = round(float((rows[sel, 1] >= 0.5).mean()), 3) if sel.any() else None
    report["mean best overlap"] = round(float(rows[:, 1].mean()), 3)
    return report


def train(train_names, val_names, steps, out):
    from genpoint3d.model.fourd.data import MOVI
    features, rgb, labels = loaded(MOVI, train_names)
    goal = targets(labels)
    val_features, val_rgb, val_labels = loaded(VAL, val_names)
    model = Finder(features[0].shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=0.05)
    for step in range(steps + 1):
        batch = torch.randint(len(rgb), (16,))
        outputs = model(picked(features, batch).cuda().float(), rgb[batch].cuda())
        loss = sum(matched_loss(o[i], m[i], goal[b].cuda()) for o, m in outputs for i, b in enumerate(batch.tolist())) / (16 * LAYERS)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (steps // 10) == 0:
            model.eval()
            frame0 = torch.arange(0, len(val_rgb), 24)
            print(step, round(float(loss), 4), "val frame 0:", found_share(found(model, picked(val_features, frame0), val_rgb[frame0]), val_labels[frame0.numpy()]), flush=True)
            model.train()
    torch.save(model.state_dict(), out)


def main():
    from genpoint3d.model.fourd.data import MOVI, movi_clips
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cache", "train"))
    p.add_argument("--clips", type=int, default=200)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    val = [f"{i:06d}" for i in range(10)]
    if args.action == "cache":
        cache(val, VAL)
        cache(movi_clips()[: args.clips], MOVI)
    else:
        train(movi_clips()[: args.clips], val, args.steps, args.out)


if __name__ == "__main__":
    main()
