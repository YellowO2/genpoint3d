# box: one image (Pi4's geometry half on a single frame, its depth head, a head where every pixel says where on its object it is, the pixels gathered into objects, and the depth redrawn from the objects)
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.fourd.data import MOVI, copied_from, held_out
from genpoint3d.model.fourd.pi4_layers import BLOCKS, GRID, SIZE, Pi4Extended

FRAMES = 24
VAL = [f"f{i:06d}" for i in range(900, 1000)]
VAL_FRAMES = (4, 16)
LEAST = 20
EDGE = 3
MOST_OBJECTS, NEAR, COARSE, ALONG = 32, 0.15, 8, 0.5
DEPTH, ON_OBJECT, MIDDLE, OWN_SIZE = 10, 0.25, 1, 0.25
SLOPES, JUMP = (1, 2, 4, 8), 0.1
KINDS = ("pixels", "distance", "shape", "edge")
WAYS = {"depth": ("depth",), "beside": ("depth", "objects"), "made": ("depth", "objects", "redrawn")}


class OneImage(Pi4Extended):
    def __init__(self, way):
        super().__init__()
        self.taught = WAYS[way]
        self.objects = self.layers if "objects" in self.taught else None
        del self.camera, self.layers
        if self.objects:
            self.objects.output = nn.Conv2d(32, 5, 1)
            nn.init.zeros_(self.objects.output.weight); nn.init.zeros_(self.objects.output.bias)

    def forward(self, start, rays):
        geometry = self.geometry(start, BLOCKS.patch_positions(len(start), GRID, GRID, start.device), together=False)
        pyramid = BLOCKS.feature_pyramid(geometry[:, 5:], SIZE, SIZE, 5)
        read = lambda head: checkpoint(lambda *p: head(p)[0], *pyramid, use_reentrant=False)
        made = dict(log_depth=read(self.depth)[:, 2])
        if self.objects:
            on_object, middle, own_size = read(self.objects).split([1, 3, 1], 1)
            made |= dict(on_object=on_object[:, 0], where=middle.permute(0, 2, 3, 1), own_size=own_size[:, 0])
            redrawn, owner = zip(*[checkpoint(gathered, *one, rays, use_reentrant=False) for one in zip(*[made[k] for k in ("log_depth", "on_object", "where", "own_size")])])
            made |= dict(redrawn=torch.stack(redrawn), owner=torch.stack(owner))
        return made


def apart(middles, sizes, seeds, seed_sizes):
    off = (middles[:, None] - seeds) * middles.new_tensor([1, 1, ALONG]) / seed_sizes[:, None]
    return torch.cat([off, ALONG * (sizes[:, None] / seed_sizes).log()[..., None]], -1).norm(dim=-1)


@torch.no_grad()
def object_seeds(middles, sizes, on):
    middles, sizes, on = [one[COARSE // 2::COARSE, COARSE // 2::COARSE].flatten(0, 1) for one in (middles, sizes, on)]
    middles, sizes = middles[on > 0], sizes[on > 0]
    near = apart(middles, sizes, middles, sizes) < 2 * NEAR
    seeds, left = [], torch.ones(len(middles), dtype=torch.bool, device=on.device)
    while left.any() and len(seeds) < MOST_OBJECTS:
        seeds.append((near[:, left].sum(1) * left).argmax())
        left &= ~near[:, seeds[-1]]
        left[seeds[-1]] = False
    chosen = torch.stack(seeds) if seeds else slice(0)
    return middles[chosen], sizes[chosen]


def gathered(log_depth, on, where, own_size, rays):
    depth = log_depth.exp()
    sizes = depth * own_size.exp()
    directions = F.pad(rays, (0, 1), value=1.0)
    middles = directions * depth[..., None] - sizes[..., None] * where
    seeds, seed_sizes = object_seeds(middles, sizes, on)
    if not len(seeds):
        return log_depth, torch.full(on.shape, -1, device=on.device)
    votes = on.sigmoid().flatten()[:, None] * torch.exp(-0.5 * (apart(middles.flatten(0, 1), sizes.flatten(), seeds, seed_sizes) / NEAR).square())
    votes = votes * votes / votes.sum(1, keepdim=True).clamp_min(1e-6)
    share, total = votes.sum(1), votes.sum(0).clamp_min(1e-6)
    distance, size = votes.T @ middles[..., 2].flatten() / total, votes.T @ sizes.flatten() / total
    placed = distance + size * where[..., 2].flatten()[:, None]
    redrawn = (votes * placed.clamp_min(1e-2).log()).sum(1) / share.clamp_min(1e-6)
    kept = share.clamp(max=1)
    return (kept * redrawn + (1 - kept) * log_depth.flatten()).reshape(on.shape), torch.where((on.flatten() > 0) & (share > 0.1), votes.argmax(1), -1).reshape(on.shape)


class Images(torch.utils.data.Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        name, t = self.images[i]
        camera, meshes = np.load(MOVI / f"{name}.camera.npz"), np.load(MOVI / f"{name}.meshes.npz")
        labels, depth = [np.load(MOVI / f"{name}.{kind}.npy", mmap_mode="r")[t].copy() for kind in ("labels384", "depth384")]
        surface, in_camera = np.load(MOVI / f"{name}.surface.npy"), camera["extrinsics"][t] @ np.load(MOVI / f"{name}.poses.npy")[:, t]
        low, high = surface.min(1), surface.max(1)
        middles, sizes = np.einsum("kij,kj->ki", in_camera[:, :3, :3], (low + high) / 2) + in_camera[:, :3, 3], np.linalg.norm(high - low, axis=-1)
        K, (height, width) = camera["intrinsics"][t], camera["hw"]
        x, y = np.meshgrid((copied_from(SIZE, width) - K[0, 2]) / K[0, 0], (copied_from(SIZE, height) - K[1, 2]) / K[1, 1])
        points = np.stack([x, y, np.ones_like(x)], -1) * depth[..., None]
        whose = np.maximum(labels.astype(int) - 1, 0)
        new = np.array([held_out(str(asset)) for asset in meshes["asset"]])
        truth = dict(rays=np.stack([x, y], -1), labels=labels.astype(np.int64), depth=depth, where=(points - middles[whose]) / sizes[whose][..., None], own_size=np.log(sizes[whose] / np.maximum(depth, 1e-3)), new=new[whose] & (labels > 0))
        return torch.from_numpy(np.load(MOVI / f"{name}.pi4enc384.npy", mmap_mode="r")[t].copy()), {k: torch.from_numpy(np.asarray(v, np.float32) if np.asarray(v).dtype.kind == "f" else v) for k, v in truth.items()}


def aligned(log_depth, truth):
    off = torch.where(truth["depth"] > 0, log_depth - truth["depth"].clamp_min(1e-3).log(), torch.nan)
    return off - off.detach().flatten(1).nanmedian(1).values[:, None, None]


def average(values, chosen):
    return (values * chosen).sum() / chosen.sum().clamp_min(1)


def slope_errors(off, true_log_depth):
    total = 0
    for stride in SLOPES:
        for along in (1, 2):
            step = lambda values: values[:, ::stride, ::stride].diff(dim=along)
            total = total + average(step(off).abs(), step(true_log_depth).abs() < JUMP)
    return total


def losses(made, truth, taught):
    valid = (truth["depth"] > 0) & ~truth["new"]
    on, parts = (truth["labels"] > 0) & valid, {}
    true_log_depth = torch.where(valid, truth["depth"].clamp_min(1e-3).log(), torch.nan)
    ways = {"depth": "log_depth"} | ({"redrawn": "redrawn"} if "redrawn" in taught else {})
    for name, key in ways.items():
        off = aligned(made[key], truth).nan_to_num(0)
        parts |= {name: DEPTH * average(off.abs(), valid) / len(ways), f"{name} slopes": DEPTH * slope_errors(off, true_log_depth) / len(ways)}
    if "objects" in taught:
        parts |= {"on object": ON_OBJECT * average(F.binary_cross_entropy_with_logits(made["on_object"], on.float(), reduction="none"), valid),
                  "where": MIDDLE * average((made["where"] - truth["where"]).norm(dim=-1), on),
                  "own size": OWN_SIZE * average((made["own_size"] - truth["own_size"]).abs(), on)}
    return parts


@torch.no_grad()
def measured(model, images, batch):
    objects, still = [], []
    for at, (start, truth) in enumerate(loader(images, batch)):
        truth = {k: v.cuda() for k, v in truth.items()}
        made = model(start.cuda(), truth["rays"][0])
        offs = [aligned(made[k], truth) for k in ("log_depth", "redrawn") if k in made]
        for k, labels in enumerate(truth["labels"]):
            clip = int(images[at * batch + k][0][1:])
            still.append([clip] + [100 * off[k][labels == 0].abs().nanmean().item() for off in offs])
            around = labels[None, None].float()
            edge = (F.max_pool2d(around, 2 * EDGE + 1, 1, EDGE) != -F.max_pool2d(-around, 2 * EDGE + 1, 1, EDGE))[0, 0]
            for body in labels.unique()[labels.unique() > 0]:
                mine = (labels == body) & (truth["depth"][k] > 0)
                if mine.sum() < LEAST:
                    continue
                row = [clip, truth["new"][k][mine][0].item(), mine.sum().item()]
                for off in offs:
                    own = off[k][mine]
                    row += [100 * v.item() for v in (own.abs().mean(), own.median().abs(), (own - own.median()).abs().mean(), (own - own.median()).abs()[edge[mine]].mean())]
                if model.objects:
                    owner = made["owner"][k]
                    best = owner[mine][owner[mine] >= 0].mode().values if (owner[mine] >= 0).any() else -2
                    row += [(made["where"][k][mine] - truth["where"][k][mine]).norm(dim=-1).mean().item(), (made["own_size"][k][mine] - truth["own_size"][k][mine]).abs().mean().item(), ((owner == best) & mine).sum().item() / ((owner == best) | mine).sum().item()]
                objects.append(row)
    return dict(objects=np.array(objects), still=np.array(still))


def shown(scores):
    objects = scores["objects"]
    lines = ["still " + " / ".join(f"{v:.2f}%" for v in scores["still"][:, 1:].mean(0))]
    for name, chosen in {"known": objects[:, 1] == 0, "new": objects[:, 1] == 1}.items():
        names = [f"{k} %" for k in KINDS] + [f"redrawn {k} %" for k in KINDS] + ["where off", "size off", "outline"]
        lines.append(f"{name} ({chosen.sum()}): " + ", ".join(f"{k} {v:.3f}" for k, v in zip(names, objects[chosen, 3:].mean(0))))
    return " | ".join(lines)


def loader(images, batch, **options):
    return torch.utils.data.DataLoader(Images(images), batch, num_workers=6, pin_memory=True, **options)


def train(args):
    names = args.clips or [n for n in sorted(p.name.split(".")[0] for p in MOVI.glob("*.pi4enc384.npy")) if n not in VAL]
    images, val = [(n, t) for n in names for t in range(FRAMES)], [(n, t) for n in args.clips or VAL for t in VAL_FRAMES]
    if args.clips:
        images = val
    torch.manual_seed(args.seed)
    model = OneImage(args.way).cuda()
    new = [p for n, p in model.named_parameters() if n.startswith("objects.")]
    brain = [p for n, p in model.named_parameters() if not n.startswith("objects.")]
    groups = [dict(params=brain, lr=args.pi4_lr)] + [dict(params=new, lr=args.lr)] * bool(new)
    optimiser = torch.optim.AdamW(groups, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    print(len(images), "images,", len(val), "val images; taught:", *model.taught, flush=True)
    print("step 0 val:", shown(measured(model, val, args.batch)), flush=True)
    draws = torch.randint(len(images), (args.steps * args.batch,), generator=torch.Generator().manual_seed(args.seed)).tolist()
    recent, started = [], time.time()
    for step, (start, truth) in enumerate(loader(images, args.batch, sampler=draws), 1):
        truth = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
        parts = losses(model(start.cuda(non_blocking=True), truth["rays"][0]), truth, model.taught)
        sum(parts.values()).backward()
        pulls = [nn.utils.clip_grad_norm_(group["params"], 1.0) for group in groups]
        optimiser.step(); optimiser.zero_grad(); schedule.step()
        recent.append({k: v.detach() for k, v in parts.items()} | {"brain's pull": pulls[0]})
        if step % args.every:
            continue
        means = {k: torch.stack([one[k] for one in recent]).mean().item() for k in recent[0]}; recent = []
        assert np.isfinite(list(means.values())).all(), means
        seconds, scores = (time.time() - started) / args.every, measured(model, val, args.batch)
        print(f"step {step} loss: " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()) + f" ({seconds:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)\n  val: {shown(scores)}", flush=True)
        np.savez(args.out / f"step{step}.npz", **scores); torch.save(model.state_dict(), args.out / "last.pt")
        started = time.time()


def compared(args):
    first, second = [np.load(path) for path in args.scores]
    a, b = first["objects"], second["objects"]
    assert (a[:, :3] == b[:, :3]).all(), "not the same objects"
    by_clip = lambda clips, values: np.array([values[clips == clip].mean() for clip in np.unique(clips)])
    shift = len(KINDS) * args.redrawn
    lines = {f"{name} {kind}": (a[chosen, 0], a[chosen, 3 + k], b[chosen, 3 + k + shift]) for name, chosen in {"known": a[:, 1] == 0, "new": a[:, 1] == 1}.items() for k, kind in enumerate(KINDS)}
    for name, (clips, one, two) in (lines | {"still": (first["still"][:, 0], first["still"][:, 1], second["still"][:, 1 + args.redrawn])}).items():
        change = by_clip(clips, two - one)
        print(f"{name}: {by_clip(clips, one).mean():.3f}% to {by_clip(clips, two).mean():.3f}%, change {change.mean():+.3f} +- {change.std(ddof=1) / len(change) ** 0.5:.3f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train"); t.add_argument("--way", choices=WAYS, required=True); t.add_argument("--seed", type=int, default=0); t.add_argument("--clips", nargs="+", help="learn these by heart: trained and scored on the same images"); t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=16); t.add_argument("--lr", type=float, default=2e-4); t.add_argument("--pi4-lr", type=float, default=1.5e-5); t.add_argument("--every", type=int, default=500); t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare"); c.add_argument("scores", nargs=2, type=Path); c.add_argument("--redrawn", action="store_true", help="the second one's redrawn depth")
    args = p.parse_args()
    {"train": train, "compare": compared}[args.command](args)


if __name__ == "__main__":
    main()
