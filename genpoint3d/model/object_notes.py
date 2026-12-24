# box: object notes: each note starts at one spot of the street, looks at the frozen brain's notes and claims one whole object over all frames; every pixel goes to the note that claims it most (kMaX-DeepLab's loss, Mask3D's starts spread over the scene)
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
from genpoint3d.model import one_brain
from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.one_brain import LEAST, MANY_FRAMES, PATCH, SHARP, STREET_VAL, STREETS_UNSEEN, WHICH, OneBrain, alike_neighbours, clip, gathered, map_loss, on_gpu, overlap, roughly, source, tag_loss
from genpoint3d.model.pi4_layers import BLOCKS

NOTES, WIDTH, ROUNDS = 200, 256, 4
NAMES = ("cars, people, poles found", "cars, people, poles torn", "cars, people, poles glued", "all found", "all torn", "all glued", "keeps its name", "IoU", "objects said", "objects there")


# box: where the notes start: spots inside things, each as unlike the ones before it as can be; other spots at every step, so that no spot is learnt by heart
@torch.no_grad()
def spread_out(tags, count, seed):
    inside = (alike_neighbours(tags) >= 4).nonzero()[:, 0]
    dice = torch.Generator(tags.device).manual_seed(seed)
    inside = inside[torch.randperm(len(inside), generator=dice, device=tags.device)[:20000]]
    each = tags.transpose(0, 1).flatten(1).T[inside]
    picks, nearest = [0], each @ each[0]
    for _ in range(count - 1):
        picks.append(int(nearest.argmin()))
        nearest = torch.maximum(nearest, each @ each[picks[-1]])
    return inside[picks]


class Round(nn.Module):
    def __init__(self):
        super().__init__()
        self.look, self.talk = [nn.MultiheadAttention(WIDTH, 8, batch_first=True) for _ in range(2)]
        self.think = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))
        self.claim = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WHICH + 2))
        for last in (self.look.out_proj, self.talk.out_proj, self.think[-1], self.claim[-1]):
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def forward(self, notes, spots, patches, elsewhere):
        mine = self.norms[0](notes)
        notes = notes + self.look(mine + spots, patches, patches, attn_mask=elsewhere, need_weights=False)[0]
        mine = self.norms[1](notes)
        notes = notes + self.talk(mine + spots, mine + spots, mine, need_weights=False)[0]
        notes = notes + self.think(self.norms[2](notes))
        return notes, self.claim(notes[0])


class ObjectNotes(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH))
        self.place = nn.Linear(6 * 8, WIDTH)
        self.start = nn.Linear(WHICH, WIDTH)
        self.rounds = nn.ModuleList(Round() for _ in range(ROUNDS))

    def placed(self, T, height, width, device):
        t, y, x = torch.meshgrid(*[torch.linspace(0, 1, n, device=device) for n in (T, height, width)], indexing="ij")
        waves = torch.stack([t, y, x], -1).flatten(0, 2)[..., None] * 2 ** torch.arange(8, device=device) * np.pi
        return self.place(torch.cat([waves.sin(), waves.cos()], -1).flatten(1))

    def forward(self, brain_notes, tags, seed=0):
        T, _, H, W = tags.shape
        height, width = H // PATCH, W // PATCH
        places = self.placed(T, height, width, tags.device)
        patches = self.patch(brain_notes.flatten(0, 1)) + places
        spots = spread_out(tags.detach(), NOTES, seed)
        t, y, x = spots // (H * W), spots % (H * W) // W, spots % W
        middle, lean, real = tags[t, :, y, x], tags.new_zeros(NOTES), tags.new_zeros(NOTES)
        own = (t * height + y // PATCH) * width + x // PATCH
        notes = (self.start(middle) + patches[own])[None]
        said = [(middle, lean, real)]
        for one in self.rounds:
            with torch.no_grad():
                claimed = torch.stack([F.avg_pool2d(claims(frame[None, :, ::4, ::4], middle, lean).softmax(0).reshape(NOTES, 1, H // 4, W // 4), PATCH // 4)[:, 0] for frame in tags], 1).flatten(1) > 0.1
                elsewhere = ~claimed & claimed.any(1, keepdim=True)
            notes, step = one(notes, places[own][None], patches[None], elsewhere)
            middle, lean = F.normalize(middle + step[:, :WHICH], dim=1), lean + step[:, WHICH]
            said.append((middle, lean, step[:, WHICH + 1]))
        return said


def claims(tags, middle, lean):
    return middle @ tags.transpose(0, 1).flatten(1) / SHARP + lean[:, None]


# box: only the notes that say they are an object take part in the answer
def answered(tags, middle, lean, real):
    objects = (real > 0).nonzero()[:, 0]
    assert len(objects), "no note says it is an object"
    return torch.stack([objects[claims(one[None], middle[objects], lean[objects]).argmax(0)].reshape(one.shape[1:]) for one in tags])


# box: each true object is given to the one note that, in the last round, claims most of it and says it is an object
@torch.no_grad()
def matched(tags, places, counts, middle, lean, real):
    share = claims(tags, middle, lean).softmax(0)
    shared = torch.zeros(NOTES, len(counts), device=tags.device).index_add(1, places, share)
    alike = 2 * shared / (share.sum(1, keepdim=True) + counts)
    return [torch.as_tensor(one, device=tags.device) for one in linear_sum_assignment(-(alike * real.sigmoid()[:, None]).cpu().numpy())]


# box: after every round, each pixel must go to the note its object was given to, and only those notes may say they are an object (kMaX-DeepLab's parts and weights)
def claim_loss(tags, places, counts, mine, theirs, middle, lean, real):
    logits = claims(tags, middle, lean)
    share = logits.softmax(0)
    owner = torch.full((len(counts),), -1, device=tags.device).index_put((theirs,), mine)
    taught = owner[places] >= 0
    wrong = F.cross_entropy(logits.T[taught], owner[places][taught])
    shared = torch.zeros(len(counts), device=tags.device).index_add(0, places[taught], share.T[taught].gather(1, owner[places][taught][:, None])[:, 0])
    dice = 1 - (2 * shared[theirs] + 1) / (share.sum(1)[mine] + counts[theirs] + 1)
    took = torch.zeros_like(real).index_fill(0, mine, 1)
    return 3 * dice.mean() + 0.3 * wrong + 3 * F.binary_cross_entropy_with_logits(real, took, weight=0.25 + 0.5 * took)


def tags_of(brain, notes, pictures):
    one = lambda note, picture: brain.tags(BLOCKS.feature_pyramid(note[None], *picture.shape[1:], 5), picture[None])[0]
    return torch.stack([checkpoint(one, note, picture, use_reentrant=False) for note, picture in zip(notes, pictures)])


def loaded(name, folder):
    given = np.linspace(0, source(name)[1] - 1, MANY_FRAMES).round().astype(int)
    b = clip(name, given, given)
    return {k: b[k] for k in ("picture", "labels", "kinds")} | {"notes": np.load(folder / f"{name}.npy").astype(np.float32)}


@torch.no_grad()
def save_notes(brain, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    def start(name):
        given = np.linspace(0, source(name)[1] - 1, MANY_FRAMES).round().astype(int)
        b = clip(name, given, given)
        return b["start"], b["picture"].shape[2:]
    names = [n for n in names if not (folder / f"{n}.npy").exists()]
    with ThreadPoolExecutor(4) as pool:
        for some in [names[i:i + 16] for i in range(0, len(names), 16)]:
            for name, (one, (H, W)) in zip(some, pool.map(start, some)):
                one = torch.from_numpy(np.ascontiguousarray(one)).cuda().float()
                np.save(folder / f"{name}.npy", brain.geometry(one, BLOCKS.patch_positions(len(one), H // PATCH, W // PATCH, "cuda"))[:, 5:].half().cpu().numpy())
    print(len(names), "streets' notes saved", flush=True)


@torch.no_grad()
def measured(brain, model, names, folder, rule=None):
    scores, one_brain.ALIKE = [], rule or one_brain.ALIKE
    for name in names:
        b = on_gpu(loaded(name, folder))
        tags = tags_of(brain, b["notes"], b["picture"])
        groups = gathered(tags) if rule else answered(tags, *model(b["notes"], tags)[-1])
        scores.append([*roughly(groups, b["labels"], b["kinds"]), overlap(groups.flatten(), b["labels"].flatten())[1].mean(), len(groups.unique()), (b["labels"].unique(return_counts=True)[1] >= LEAST).sum().item()])
    return ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, np.nanmean(np.array(scores), 0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=Path, required=True, help="one_brain.py's weights the map starts from"); p.add_argument("--clips", nargs="+", help="learn these by heart"); p.add_argument("--streets", type=int, default=100); p.add_argument("--steps", type=int, required=True); p.add_argument("--every", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--map-lr", type=float, default=2e-5, help="0: the tags stay as they are, made once for each street"); p.add_argument("--folder", type=Path, default=Path.home() / "outputs/one_brain/brain_notes"); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    brain = OneBrain().cuda(); brain.load_state_dict(torch.load(args.map, map_location="cuda"))
    model = ObjectNotes().cuda()
    names = args.clips or [str(n) for n in rng.permutation(sorted({q.stem for q in STREET_MANY.glob("scene_*.npz")} - {*STREETS_UNSEEN}))[:args.streets]]
    val = args.clips or STREET_VAL
    save_notes(brain, [*names, *val], args.folder)
    brain.requires_grad_(False); brain.map.requires_grad_(True); brain.picture.requires_grad_(True)
    reader = [*brain.map.parameters(), *brain.picture.parameters()]
    optimiser = torch.optim.AdamW([{"params": model.parameters(), "lr": args.lr}, {"params": reader, "lr": args.map_lr}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1, (s + 1) / 50) * (1 - s / args.steps) ** 0.9)
    args.out.mkdir(parents=True, exist_ok=True)
    by_rule = lambda step: [print(f"step {step} val, the rule at {alike}:", measured(brain, model, val, args.folder, alike), flush=True) for alike in (0.8, 0.75)]
    by_rule(0)
    order = [names[i] for _ in range(args.steps // len(names) + 1) for i in rng.permutation(len(names))][:args.steps]
    recent, kept, began = [], {}, time.time()
    with ThreadPoolExecutor(4) as pool:
        coming = [pool.submit(loaded, n, args.folder) for n in order[:4]]
        for step in range(1, args.steps + 1):
            b = on_gpu(coming.pop(0).result())
            if step + 3 < len(order):
                coming.append(pool.submit(loaded, order[step + 3], args.folder))
            name = order[step - 1]
            if args.map_lr:
                tags = tags_of(brain, b["notes"], b["picture"])
            else:
                if name not in kept:
                    with torch.no_grad():
                        kept[name] = tags_of(brain, b["notes"], b["picture"]).half().cpu()
                tags = kept[name].cuda().float()
            said = model(b["notes"], tags, seed=step)
            down, across = rng.integers(0, 2, 2)
            known = (labels := b["labels"][:, down::2, across::2].flatten()) > 0
            some = tags[:, :, down::2, across::2].transpose(0, 1).flatten(1)[:, known][None]
            places, counts = labels[known].unique(return_inverse=True, return_counts=True)[1:]
            given = matched(some, places, counts, *said[-1])
            loss = sum(checkpoint(claim_loss, some, places, counts, *given, *one, use_reentrant=False) for one in said) / len(said)
            if args.map_lr:
                loss = loss + tag_loss(tags, b["labels"]) + map_loss(tags, b["labels"], b["kinds"])
            assert loss.isfinite(), name
            loss.backward()
            nn.utils.clip_grad_norm_([*model.parameters(), *reader], 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad(); recent.append(loss.detach())
            if step % 50 == 0:
                print(f"step {step}: loss {torch.stack(recent).mean():.4f} ({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); recent = []
            if step % args.every == 0:
                print(f"step {step} val:", measured(brain, model, val, args.folder), flush=True); by_rule(step)
                if not args.clips:
                    print(f"step {step} learned:", measured(brain, model, names[:15], args.folder), flush=True)
                torch.save({"notes": model.state_dict(), "map": brain.map.state_dict(), "picture": brain.picture.state_dict()}, args.out / "model.pt")


if __name__ == "__main__":
    main()
