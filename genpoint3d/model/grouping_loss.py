# box: a test of the map's loss: the grouping rule runs in training too, and where it tears an object or glues two, the tags there are corrected; the brain is frozen, its notes saved once
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.optimize import linear_sum_assignment
from genpoint3d.model import one_brain
from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.one_brain import ALIKE, LEAST, MANY_FRAMES, PATCH, STREET_VAL, STREETS_UNSEEN, WHICH, brain_from, clip, gathered, map_loss, on_gpu, overlap, roughly, source, tag_loss
from genpoint3d.model.pi4_layers import BLOCKS

ROOM = 0.1
NAMES = ("cars, people, poles found", "cars, people, poles torn", "cars, people, poles glued", "all found", "all torn", "all glued", "keeps its name", "IoU", "groups said", "groups that are a thing", "things there")


def average(each, places, count):
    return F.normalize(torch.zeros(count, WHICH, device=each.device).index_add(0, places, each), dim=1)


def inside(labels):
    padded = F.pad(labels[:, None].float(), (1, 1, 1, 1), mode="replicate")
    return (F.max_pool2d(padded, 3, 1)[:, 0] == labels) & (-F.max_pool2d(-padded, 3, 1)[:, 0] == labels)


# box: each true object owns the group that is mostly it, one group each; one that has none (glued into another) owns its own average tag
@torch.no_grad()
def owned(each, groups, places, counts):
    G, L = int(groups.max()) + 1, len(counts)
    shared = torch.bincount(groups * L + places, minlength=G * L).reshape(G, L).float()
    iou = shared / (shared.sum(1, keepdim=True) + counts - shared)
    g, body = [torch.as_tensor(one, device=each.device) for one in linear_sum_assignment(-iou.cpu().numpy())]
    mostly = shared[g].argmax(1) == body
    group_middles, targets = average(each, groups, G), average(each, places, L)
    owner = torch.full((L,), -1, device=each.device).index_put((body[mostly],), g[mostly])
    targets[body[mostly]] = group_middles[g[mostly]]
    return owner, targets, group_middles


# box: every pixel the rule put in the wrong group is pulled to its object's own group and pushed out of the group it was put in, past the rule's own line
def grouping_loss(tags, labels):
    groups = gathered(tags.detach()).unique(return_inverse=True)[1].flatten()
    places, counts = labels.flatten().unique(return_inverse=True, return_counts=True)[1:]
    each = tags.transpose(0, 1).flatten(1).T
    owner, targets, group_middles = owned(each.detach(), groups, places, counts)
    wrong = ((owner[places] != groups) & (labels.flatten() > 0) & inside(labels).flatten() & (counts[places] >= LEAST)).nonzero()[:, 0]
    if not len(wrong):
        return each.sum() * 0
    own, given = [(each[wrong] * one).sum(1) for one in (targets[places[wrong]], group_middles[groups[wrong]])]
    missed = (ALIKE + ROOM - own).relu() + (given - ALIKE + ROOM).relu()
    summed = torch.zeros(len(counts), device=tags.device).index_add(0, places[wrong], missed)
    return (summed / torch.bincount(places[wrong], minlength=len(counts)).clamp(min=LEAST)).sum() / (counts >= LEAST).sum()


# box: one street's scores; a group of LEAST pixels or more that overlaps no one thing by half is a fake one
def scored(groups, b):
    ious = overlap(groups.flatten(), b["labels"].flatten())[1]
    return [*roughly(groups, b["labels"], b["kinds"]), ious.mean(), (groups.unique(return_counts=True)[1] >= LEAST).sum().item(), (ious > 0.5).sum(), len(ious)]


def tags_of(brain, notes, pictures):
    one = lambda note, picture: brain.read(BLOCKS.feature_pyramid(note[None], *picture.shape[1:], 5), picture[None])
    tags, sure, _ = zip(*[checkpoint(one, *each, use_reentrant=False) for each in zip(notes, pictures)])
    return torch.cat(tags), torch.cat(sure)


# how alike each pixel's tag is to the average tag of its true thing, from 0 to 1
def alikeness(tags, labels):
    places = labels.flatten().unique(return_inverse=True)[1]
    each = tags.detach().transpose(0, 1).flatten(1).T
    return (each * average(each, places, len(places.unique()))[places]).sum(1).clamp(0, 1).reshape(labels.shape)


# box: the loss of how sure the map is: it should say how alike its tag is to its thing's own
def sure_loss(sure, tags, labels):
    return F.binary_cross_entropy_with_logits(sure, alikeness(tags, labels))


def frames_of(name):
    given = np.linspace(0, source(name)[1] - 1, MANY_FRAMES).round().astype(int)
    return clip(name, given, given)


def loaded(name, folder):
    b = frames_of(name)
    return {k: b[k] for k in ("picture", "labels", "kinds")} | {"notes": np.load(folder / f"{name}.npy").astype(np.float32)}


@torch.no_grad()
def save_notes(brain, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if not (folder / f"{n}.npy").exists()]
    with ThreadPoolExecutor(4) as pool:
        for some in [names[i:i + 8] for i in range(0, len(names), 8)]:
            for name, b in zip(some, pool.map(frames_of, some)):
                H, W = b["picture"].shape[2:]
                one = torch.from_numpy(np.ascontiguousarray(b["start"])).cuda().float()
                np.save(folder / f"{name}.npy", brain.geometry(one, BLOCKS.patch_positions(len(one), H // PATCH, W // PATCH, "cuda"))[:, 5:].half().cpu().numpy())
    print(len(names), "streets' notes saved", flush=True)


@torch.no_grad()
def measured(brain, names, folder, alike):
    scores, one_brain.ALIKE = [], alike
    for name in names:
        b = on_gpu(loaded(name, folder))
        tags, sure = tags_of(brain, b["notes"], b["picture"])
        unsure, groups = sure.sigmoid() < alike, gathered(tags)
        L = b["labels"].long(); count = int(L.max()) + 1
        shared = torch.bincount((groups * count + L).flatten(), minlength=(int(groups.max()) + 1) * count).reshape(-1, count)
        wrong = (shared.argmax(1)[groups] != L) & (L > 0)
        scores.append([*scored(groups, b), *scored(gathered(tags, unsure), b), unsure.float().mean().item(), wrong[~unsure].float().mean().item(), wrong[unsure].float().mean().item() if unsure.any() else np.nan])
    one_brain.ALIKE = ALIKE
    middle = np.nanmean(np.array(scores, dtype=float), 0)
    return " | ".join([", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, part)) for part in (middle[:len(NAMES)], middle[len(NAMES):2 * len(NAMES)])]) + f" | unsure {middle[-3]:.3f} of the pixels, in a wrong group: of the sure {middle[-2]:.4f}, of the unsure {middle[-1]:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights the map starts from"); p.add_argument("--init", type=Path, help="weights this script saved, to go on from"); p.add_argument("--weight", type=float, required=True, help="of the grouping loss; 0 is the old loss alone"); p.add_argument("--streets", type=int, default=300); p.add_argument("--sure_only", action="store_true", help="the map held, only how sure it is learns")
    p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=4); p.add_argument("--every", type=int, default=100); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = brain_from(args.map, "cuda")
    names = [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    save_notes(brain, [*names, *STREET_VAL], args.folder)
    if args.init:
        kept = torch.load(args.init, map_location="cuda"); brain.map.load_state_dict(kept["map"]); brain.picture.load_state_dict(kept["picture"])
        if "sure" in kept:
            brain.sure.load_state_dict(kept["sure"])
    brain.requires_grad_(False)
    if args.sure_only:
        optimiser = torch.optim.AdamW(brain.sure.requires_grad_(True).parameters(), lr=args.lr, weight_decay=0.05); reader, picture = [], [*brain.sure.parameters()]
    else:
        reader = [*brain.map.requires_grad_(True).parameters()]; picture = [*brain.picture.requires_grad_(True).parameters(), *brain.sure.requires_grad_(True).parameters()]
        optimiser = torch.optim.AdamW([{"params": reader, "lr": args.lr}, {"params": picture, "lr": 5 * args.lr}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * s / args.steps)))
    args.out.mkdir(parents=True, exist_ok=True)

    def look(step):
        for alike in (0.8, 0.75):
            print(f"step {step} val at {alike}:", measured(brain, STREET_VAL, args.folder, alike), flush=True)
        print(f"step {step} learned at 0.8:", measured(brain, names[:15], args.folder, 0.8), flush=True)

    order = [n for _ in range(args.steps * args.batch // len(names) + 1) for n in rng.permutation(names)][:args.steps * args.batch]
    recent, began = [], time.time()
    with ThreadPoolExecutor(4) as pool:
        coming = [pool.submit(loaded, n, args.folder) for n in order[:6]]
        for i, name in enumerate(order):
            b = on_gpu(coming.pop(0).result())
            if i + 6 < len(order):
                coming.append(pool.submit(loaded, order[i + 6], args.folder))
            tags, sure = tags_of(brain, b["notes"], b["picture"])
            if args.sure_only:
                terms = torch.stack([sure_loss(sure, tags, b["labels"])]); loss = terms[0]
            else:
                terms = torch.stack([tag_loss(tags, b["labels"]), map_loss(tags, b["labels"], b["kinds"]), grouping_loss(tags, b["labels"]), sure_loss(sure, tags, b["labels"])])
                loss = terms[0] + terms[1] + args.weight * terms[2] + terms[3]
            assert loss.isfinite(), name
            (loss / args.batch).backward(); recent.append(terms.detach())
            if (i + 1) % args.batch:
                continue
            step = (i + 1) // args.batch
            nn.utils.clip_grad_norm_([*reader, *picture], 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % 25 == 0:
                print(f"step {step}: losses", *[f"{v:.4f}" for v in torch.stack(recent).mean(0).tolist()], f"({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); recent = []
            if step % args.every == 0:
                look(step)
                torch.save({"map": brain.map.state_dict(), "picture": brain.picture.state_dict(), "sure": brain.sure.state_dict()}, args.out / f"step{step}.pt")


if __name__ == "__main__":
    main()
