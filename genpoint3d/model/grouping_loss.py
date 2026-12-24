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
from genpoint3d.model.one_brain import ALIKE, LEAST, MANY_FRAMES, PATCH, STREET_VAL, STREETS_UNSEEN, WHICH, OneBrain, Picture, clip, gathered, map_loss, on_gpu, overlap, roughly, source, tag_loss
from genpoint3d.model.matches import Matches
from genpoint3d.model.pi4_layers import BLOCKS

ROOM = 0.1
FLOW_SCALE = (1 / 16, 1 / 16, 1)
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
    one = lambda note, picture: brain.tags(BLOCKS.feature_pyramid(note[None], *picture.shape[1:], 5), picture[None])
    return torch.cat([checkpoint(one, *each, use_reentrant=False) for each in zip(notes, pictures)])


def frames_of(name):
    given = np.linspace(0, source(name)[1] - 1, MANY_FRAMES).round().astype(int)
    return clip(name, given, given)


def loaded(name, folder, flows=None):
    b = frames_of(name)
    if flows:
        b["picture"] = np.concatenate([b["picture"], np.load(flows / f"{name}.npy").astype(np.float32) * np.array(FLOW_SCALE, np.float32)[:, None, None]], 1)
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
def save_flows(brain, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if not (folder / f"{n}.npy").exists()]
    matches = Matches().cuda().eval()
    with ThreadPoolExecutor(4) as pool:
        for some in [names[i:i + 8] for i in range(0, len(names), 8)]:
            for name, b in zip(some, pool.map(frames_of, some)):
                start, picture = [torch.from_numpy(np.ascontiguousarray(b[k])).cuda().float() for k in ("start", "picture")]
                notes = brain.geometry(start, BLOCKS.patch_positions(len(start), *[n // PATCH for n in picture.shape[2:]], "cuda"))
                np.save(folder / f"{name}.npy", matches.flow(start, notes, picture).half().cpu().numpy())
    print(len(names), "streets' flows saved", flush=True)


# box: the flow to the next frame gets a reader of its own beside the picture's, and what the two see is added
class PictureAndFlow(nn.Module):
    def __init__(self, picture):
        super().__init__()
        self.picture, self.flow = picture, Picture()

    def forward(self, both):
        self.seen = self.picture(both[:, :3]), self.flow(both[:, 3:])
        return [a + b for a, b in zip(*self.seen)]


def with_flow(brain):
    brain.picture = PictureAndFlow(brain.picture).cuda()


@torch.no_grad()
def measured(brain, names, folder, flows, alike):
    scores, one_brain.ALIKE = [], alike
    for name in names:
        b = on_gpu(loaded(name, folder, flows))
        groups = gathered(tags_of(brain, b["notes"], b["picture"]))
        scores.append(scored(groups, b))
    one_brain.ALIKE = ALIKE
    return ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, np.nanmean(np.array(scores), 0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights the map starts from"); p.add_argument("--init", type=Path, help="weights this script saved, to go on from"); p.add_argument("--flow", type=Path, help="where the flow maps are kept; the map reads them beside the picture"); p.add_argument("--weight", type=float, required=True, help="of the grouping loss; 0 is the old loss alone"); p.add_argument("--streets", type=int, default=300)
    p.add_argument("--steps", type=int, required=True); p.add_argument("--batch", type=int, default=4); p.add_argument("--every", type=int, default=100); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = OneBrain().cuda(); brain.load_state_dict(torch.load(args.map, map_location="cuda"))
    names = [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    save_notes(brain, [*names, *STREET_VAL], args.folder)
    if args.init:
        kept = torch.load(args.init, map_location="cuda"); brain.map.load_state_dict(kept["map"]); brain.picture.load_state_dict(kept["picture"])
    if args.flow:
        save_flows(brain, [*names, *STREET_VAL], args.flow); with_flow(brain)
    brain.requires_grad_(False); reader = [*brain.map.requires_grad_(True).parameters()]; picture = [*brain.picture.requires_grad_(True).parameters()]
    optimiser = torch.optim.AdamW([{"params": reader, "lr": args.lr}, {"params": picture, "lr": 5 * args.lr}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * s / args.steps)))
    args.out.mkdir(parents=True, exist_ok=True)

    def look(step):
        for alike in (0.8, 0.75):
            print(f"step {step} val at {alike}:", measured(brain, STREET_VAL, args.folder, args.flow, alike), flush=True)
        print(f"step {step} learned at 0.8:", measured(brain, names[:15], args.folder, args.flow, 0.8), flush=True)

    order = [n for _ in range(args.steps * args.batch // len(names) + 1) for n in rng.permutation(names)][:args.steps * args.batch]
    recent, began = [], time.time()
    with ThreadPoolExecutor(4) as pool:
        coming = [pool.submit(loaded, n, args.folder, args.flow) for n in order[:6]]
        for i, name in enumerate(order):
            b = on_gpu(coming.pop(0).result())
            if i + 6 < len(order):
                coming.append(pool.submit(loaded, order[i + 6], args.folder, args.flow))
            tags = tags_of(brain, b["notes"], b["picture"])
            terms = torch.stack([tag_loss(tags, b["labels"]), map_loss(tags, b["labels"], b["kinds"]), grouping_loss(tags, b["labels"])])
            loss = terms[0] + terms[1] + args.weight * terms[2]
            assert loss.isfinite(), name
            (loss / args.batch).backward(); recent.append(terms.detach())
            if (i + 1) % args.batch:
                continue
            step = (i + 1) // args.batch
            nn.utils.clip_grad_norm_([*reader, *picture], 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            if step % 25 == 0:
                print(f"step {step}: tags, map, grouping", *[f"{v:.4f}" for v in torch.stack(recent).mean(0).tolist()], f"({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); recent = []
            if step % args.every == 0:
                look(step)
                if args.flow:
                    print(f"step {step} what the flow adds against what the picture adds, at the four sizes:", *[f"{(b.norm() / a.norm()).item():.2f}" for a, b in zip(*brain.picture.seen)], flush=True)
                torch.save({"map": brain.map.state_dict(), "picture": brain.picture.state_dict()}, args.out / f"step{step}.pt")


if __name__ == "__main__":
    main()
