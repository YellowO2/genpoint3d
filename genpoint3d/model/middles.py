# box: Find by middles (Panoptic-DeepLab): every pixel says how much it is the middle of its thing and where that middle is (in steps of REACH pixels, so that a head started at zero can reach far middles); the things are the peaks, and each pixel joins the peak it points to. The brain is frozen, its notes saved once
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.grouping_loss import loaded, save_notes
from genpoint3d.model.one_brain import CARS_PEOPLE_POLES, STREET_VAL, STREETS_UNSEEN, brain_from, gathered, map_loss, on_gpu, roughly, tag_loss
from genpoint3d.model.pi4_layers import BLOCKS

SPREAD, PEAK, AROUND, MOST = 3, 0.1, 5, 200
POLE = 38
HEAT, ARROWS = 200, 0.01
REACH = 64


def read(brain, notes, pictures):
    one = lambda note, picture: brain.read(BLOCKS.feature_pyramid(note[None], *picture.shape[1:], 5), picture[None])
    tags, _, middle = zip(*[checkpoint(one, *each, use_reentrant=False) for each in zip(notes, pictures)])
    middle = torch.cat(middle)
    return torch.cat(tags), torch.cat([middle[:, :1], REACH * middle[:, 1:]], 1)


# where each true thing's middle is in each frame, every pixel's arrow to its own, and the heat: a bump of SPREAD pixels on every middle
@torch.no_grad()
def wanted(labels):
    T, H, W = labels.shape
    rows, columns = [one.float().flatten() for one in torch.meshgrid(torch.arange(H, device=labels.device), torch.arange(W, device=labels.device), indexing="ij")]
    heat, arrows = [], []
    for frame in labels:
        places, counts = frame.flatten().unique(return_inverse=True, return_counts=True)[1:]
        middle = torch.stack([torch.zeros(len(counts), device=labels.device).index_add(0, places, one) / counts for one in (rows, columns)], 1)
        arrows.append((middle[places] - torch.stack([rows, columns], 1)).T.reshape(2, H, W))
        heat.append(torch.stack([(-((rows - some[:, :1]) ** 2 + (columns - some[:, 1:]) ** 2) / (2 * SPREAD ** 2)).exp().amax(0) for some in middle.split(64)]).amax(0).reshape(H, W))
    return torch.stack(heat), torch.stack(arrows)


# box: the losses of the middles, as Panoptic-DeepLab: the heat by squares, the arrows by distance; every thing in every frame the same, so that the road and the buildings do not drown the cars, people and poles
def middle_loss(middle, labels):
    heat, arrows = wanted(labels)
    off = (middle[:, 1:] - arrows).abs().sum(1) / 2
    places = (labels + (int(labels.max()) + 1) * torch.arange(len(labels), device=labels.device)[:, None, None]).flatten().unique(return_inverse=True)[1]
    each = torch.zeros(int(places.max()) + 1, device=off.device).index_add(0, places, off.flatten()) / torch.bincount(places).clamp(min=1)
    return torch.stack([HEAT * (middle[:, 0] - heat).square().mean(), ARROWS * each.mean()])


# box: the things are the peaks of the heat; each pixel joins the peak nearest to where its arrow points
@torch.no_grad()
def grouped(middle):
    T, _, H, W = middle.shape
    heat, arrows = middle[:, 0], middle[:, 1:]
    peaks = (heat == F.max_pool2d(heat[:, None], AROUND, 1, AROUND // 2)[:, 0]) & (heat > PEAK)
    rows, columns = torch.meshgrid(torch.arange(H, device=middle.device), torch.arange(W, device=middle.device), indexing="ij")
    names = []
    for t in range(T):
        found = peaks[t].nonzero().float()
        found = found[heat[t][peaks[t]].argsort(descending=True)[:MOST]]
        if not len(found):
            names.append(torch.zeros(H, W, dtype=torch.long, device=middle.device)); continue
        pointed = torch.stack([rows + arrows[t, 0], columns + arrows[t, 1]], -1).reshape(-1, 2)
        names.append(torch.cdist(pointed, found).argmin(1).reshape(H, W) + 1)
    return torch.stack(names)


def frame_by_frame(groups, b):
    poles = torch.where(b["kinds"] == POLE, b["kinds"], -1)
    return [[*roughly(groups[t:t + 1], b["labels"][t:t + 1], b["kinds"])[:3], *roughly(groups[t:t + 1], b["labels"][t:t + 1], poles)[:3]] for t in range(len(groups))]


@torch.no_grad()
def measured(brain, names, folder):
    ours, middles = [], []
    for name in names:
        b = on_gpu(loaded(name, folder))
        tags, middle = read(brain, b["notes"], b["picture"])
        ours += frame_by_frame(gathered(tags), b); middles += frame_by_frame(grouped(middle), b)
    said = lambda rows, part: " / ".join(f"{v:.3f}" for v in np.nanmean(np.array(rows, dtype=float), 0)[part])
    return f"found / torn / glued, frame by frame: cars, people, poles: the middles {said(middles, slice(0, 3))}, the rule on these weights {said(ours, slice(0, 3))} | poles alone: the middles {said(middles, slice(3, 6))}, the rule {said(ours, slice(3, 6))}"


# a quick look: peaks said for each true thing over 50 px, and how many pixels the arrows miss their middle by, on cars, people and poles and on the rest
@torch.no_grad()
def glance(brain, names, folder):
    peaks, things, missed, rest = 0, 0, [], []
    for name in names:
        b = on_gpu(loaded(name, folder))
        middle = read(brain, b["notes"], b["picture"])[1]
        heat, arrows = wanted(b["labels"])
        peaks += ((middle[:, 0] == F.max_pool2d(middle[:, :1], AROUND, 1, AROUND // 2)[:, 0]) & (middle[:, 0] > PEAK)).sum().item()
        things += sum((torch.bincount(frame.flatten()) >= 50).sum().item() for frame in b["labels"])
        off, ours = (middle[:, 1:] - arrows).norm(dim=1), torch.isin(b["kinds"][b["labels"].long()], torch.tensor(CARS_PEOPLE_POLES, device="cuda"))
        missed.append(off[ours]); rest.append(off[~ours & (b["labels"] > 0)])
    return f"{peaks / things:.2f} peaks a thing, arrows off by {torch.cat(missed).median().item():.1f} px on cars, people, poles, {torch.cat(rest).median().item():.1f} px on the rest"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights the brain comes from"); p.add_argument("--init", type=Path, required=True, help="the map reader to start from, as grouping_loss.py saves it"); p.add_argument("--streets", type=int, default=1200)
    p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=4); p.add_argument("--every", type=int, default=200); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = brain_from(args.map, "cuda")
    names = [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    save_notes(brain, [*names, *STREET_VAL], args.folder)
    kept = torch.load(args.init, map_location="cuda"); brain.map.load_state_dict(kept["map"]); brain.picture.load_state_dict(kept["picture"])
    brain.requires_grad_(False)
    reader, fresh = [*brain.map.requires_grad_(True).parameters()], [*brain.picture.requires_grad_(True).parameters(), *brain.middle.requires_grad_(True).parameters(), *brain.reach.requires_grad_(True).parameters()]
    optimiser = torch.optim.AdamW([{"params": reader, "lr": args.lr}, {"params": fresh, "lr": 5 * args.lr}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * s / args.steps)))
    args.out.mkdir(parents=True, exist_ok=True)
    print("step 0 val:", measured(brain, STREET_VAL, args.folder), flush=True)
    order = [n for _ in range(args.steps * args.batch // len(names) + 1) for n in rng.permutation(names)][:args.steps * args.batch]
    recent, began = [], time.time()
    with ThreadPoolExecutor(4) as pool:
        coming = [pool.submit(loaded, n, args.folder) for n in order[:6]]
        for i, name in enumerate(order):
            b = on_gpu(coming.pop(0).result())
            if i + 6 < len(order):
                coming.append(pool.submit(loaded, order[i + 6], args.folder))
            tags, middle = read(brain, b["notes"], b["picture"])
            terms = torch.cat([torch.stack([tag_loss(tags, b["labels"]), map_loss(tags, b["labels"], b["kinds"])]), middle_loss(middle, b["labels"])])
            assert terms.isfinite().all(), name
            (terms.sum() / args.batch).backward(); recent.append(terms.detach())
            if (i + 1) % args.batch:
                continue
            step = (i + 1) // args.batch
            nn.utils.clip_grad_norm_([*reader, *fresh], 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % 25 == 0:
                print(f"step {step} glance at 2 learned streets:", glance(brain, names[:2], args.folder), flush=True)
            if step % 25 == 0:
                print(f"step {step}: tags, map, heat, arrows", *[f"{v:.4f}" for v in torch.stack(recent).mean(0).tolist()], f"({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); recent = []
            if step % args.every == 0:
                print(f"step {step} val:", measured(brain, STREET_VAL, args.folder), flush=True)
                print(f"step {step} learned:", measured(brain, names[:15], args.folder), flush=True)
                torch.save({"map": brain.map.state_dict(), "picture": brain.picture.state_dict(), "middle": brain.middle.state_dict(), "reach": brain.reach.state_dict(), "optimiser": optimiser.state_dict()}, args.out / f"step{step}.pt")


if __name__ == "__main__":
    main()
