# box: one image (MoGe-2's model, losses and rates; beside its point head, a head where every pixel says where on its object it is, the pixels gathered into objects, and the depth redrawn from the objects)
import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.checkpoint import checkpoint
from genpoint3d.model.fourd.data import MOVI, copied_from, held_out

MOGE = Path.home() / "src/MoGe"
ROOMS = Path.home() / "scratch/cache/hypersim384"
sys.path.insert(0, str(MOGE))
from moge.model.v2 import MoGeModel
from moge.train.losses import affine_invariant_global_loss, affine_invariant_local_loss, edge_loss
from moge.utils.geometry_torch import recover_focal_shift

WEIGHTS = "microsoft/moge-2-vits-normal"
SIZE = 384
TOKENS = 729
FRAMES = 24
VAL = [f"f{i:06d}" for i in range(900, 1000)]
VAL_FRAMES = (4, 16)
LEAST = 20
EDGE = 3
MOST_OBJECTS, NEAR, COARSE, ALONG = 128, 0.1, 4, 0.5
TOGETHER = 4
PLACE = 0.3
APART, AT_ONCE = 2, 32
THIN = 0.9
GROUPS = {"toys": ("known", "new"), "rooms": ("thick", "thin")}
KINDS = ("pixels", "distance", "shape", "edge")
WAYS = {"depth": ("depth",), "shapes": ("depth", "shapes"), "placed": ("depth", "shapes", "placed"), "sharing": ("depth", "objects"), "beside": ("depth", "objects", "grouping"), "made": ("depth", "objects", "grouping", "redrawn", "trust"), "forced": ("depth", "objects", "grouping", "redrawn")}


class OneImage(MoGeModel):
    @classmethod
    def started(cls, start):
        if start == "moge":
            return cls.from_pretrained(WEIGHTS)
        model = cls(**torch.load(hf_hub_download(WEIGHTS, "model.pt"), map_location="cpu", weights_only=True)["model_config"])
        model.init_weights()
        return model

    def knowing(self, way):
        self.taught = WAYS[way]
        del self.normal_head, self.mask_head, self.scale_head
        self.neck.register_forward_hook(lambda *passed: setattr(self, "notes", passed[-1]))
        if "objects" in self.taught:
            self.objects_head = deepcopy(self.points_head)
            self.objects_head.output_blocks[-1] = nn.Conv2d(self.points_head.output_blocks[-1].in_channels, 6, 1)
            nn.init.zeros_(self.objects_head.output_blocks[-1].weight); nn.init.zeros_(self.objects_head.output_blocks[-1].bias)
        self.enable_gradient_checkpointing(); self.enable_mixed_precision()
        return self

    def forward(self, image, rays, focal):
        points = super().forward(image, TOKENS)["points"].float()
        _, shift = recover_focal_shift(points, focal=focal)
        depth = (points[..., 2] + shift[:, None, None]).clamp_min(1e-3)
        made = dict(points=points, log_depth=depth.log())
        if "objects" in self.taught:
            said = F.interpolate(self.objects_head(self.notes)[-1].float(), (SIZE, SIZE), mode="bilinear")
            made |= dict(on_object=said[:, 0], where=said[:, 1:4].permute(0, 2, 3, 1), own_size=said[:, 4], trust=said[:, 5] if "trust" in self.taught else torch.full_like(said[:, 5], 20))
        if "redrawn" in self.taught or "objects" in self.taught and not torch.is_grad_enabled():
            redrawn, owner = zip(*[checkpoint(gathered, *one, *object_seeds(*said_middles(one[0], one[2], one[3], one[5]), one[1]), use_reentrant=False) for one in zip(*[made[k] for k in ("log_depth", "on_object", "where", "own_size", "trust")], rays)])
            made |= dict(redrawn=torch.stack(redrawn), owner=torch.stack(owner))
        return made


def apart_squared(middles, sizes, seeds, seed_sizes):
    flat = middles.new_tensor([1, 1, ALONG])
    return (torch.cdist(middles * flat, seeds * flat) / seed_sizes).square() + (ALONG * (sizes[:, None] / seed_sizes).log()).square()


@torch.no_grad()
def object_seeds(middles, sizes, on):
    middles, sizes, on = [one[COARSE // 2::COARSE, COARSE // 2::COARSE].flatten(0, 1) for one in (middles, sizes, on)]
    middles, sizes = middles[on > 0], sizes[on > 0]
    near = apart_squared(middles, sizes, middles, sizes) < (2 * NEAR) ** 2
    seeds, left, count = [], torch.ones(len(middles), dtype=torch.bool, device=on.device), near.sum(1)
    while left.any() and len(seeds) < MOST_OBJECTS:
        seeds.append((count * left).argmax())
        gone = near[:, seeds[-1]] & left
        gone[seeds[-1]] = True
        count -= near[:, gone].sum(1)
        left &= ~gone
    chosen = torch.stack(seeds) if seeds else slice(0)
    return middles[chosen], sizes[chosen]


def said_middles(log_depth, where, own_size, rays):
    depth = log_depth.exp()
    sizes = depth * own_size.exp()
    return F.pad(rays, (0, 1), value=1.0) * depth[..., None] - sizes[..., None] * where, sizes


def gathered(log_depth, on, where, own_size, trust, rays, seeds, seed_sizes):
    middles, sizes = said_middles(log_depth, where, own_size, rays)
    if not len(seeds):
        return log_depth, torch.full(on.shape, -1, device=on.device)
    votes = on.sigmoid().flatten()[:, None] * torch.exp(-0.5 * apart_squared(middles.flatten(0, 1), sizes.flatten(), seeds, seed_sizes) / NEAR ** 2)
    votes = votes * votes / votes.sum(1, keepdim=True).clamp_min(1e-6)
    share, total = votes.sum(1), votes.sum(0).clamp_min(1e-6)
    distance, size = votes.T @ middles[..., 2].flatten() / total, votes.T @ sizes.flatten() / total
    placed = distance + size * where[..., 2].flatten()[:, None]
    redrawn = (votes * placed.clamp_min(1e-2).log()).sum(1) / share.clamp_min(1e-6)
    kept = share.clamp(max=1) * trust.sigmoid().flatten()
    return (kept * redrawn + (1 - kept) * log_depth.flatten()).reshape(on.shape), torch.where((on.flatten() > 0) & (share > 0.1), votes.argmax(1), -1).reshape(on.shape)


class Toys(torch.utils.data.Dataset):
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
        truth = dict(rays=np.stack([x, y], -1), focal=np.float32(np.hypot(K[0, 0] * 2 / width, K[1, 1] * 2 / height) / 2), points=points, labels=labels.astype(np.int64), depth=depth, where=(points - middles[whose]) / sizes[whose][..., None], own_size=np.log(sizes[whose] / np.maximum(depth, 1e-3)), new=new[whose] & (labels > 0), place=int(name[1:]))
        return tensors(np.load(MOVI / f"{name}.npy", mmap_mode="r")[t].copy(), truth)


class Rooms(torch.utils.data.Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        room = np.load(self.images[i])
        labels, depth, K = room["labels"].astype(np.int64), room["depth"], room["K"]
        at = np.arange(SIZE) + 0.5
        x, y = np.meshgrid((at - K[0, 2]) / K[0, 0], (at - K[1, 2]) / K[1, 1])
        points, whose = np.stack([x, y, np.ones_like(x)], -1) * depth[..., None], np.maximum(labels - 1, 0)
        truth = dict(rays=np.stack([x, y], -1), focal=np.hypot(K[0, 0] * 2 / SIZE, K[1, 1] * 2 / SIZE) / 2, points=points, labels=labels, depth=depth, where=(points - room["middles"][whose]) / room["sizes"][whose][..., None], own_size=np.log(room["sizes"][whose] / np.maximum(depth, 1e-3)), new=np.zeros_like(labels, bool), place=int(self.images[i].name.split(".")[0].replace("ai_", "").replace("_", "")))
        return tensors(room["picture"], truth)


def tensors(picture, truth):
    truth = {k: np.asarray(v) for k, v in truth.items()}
    return torch.from_numpy(picture).permute(2, 0, 1).float() / 255, {k: torch.from_numpy(np.asarray(v, np.float32) if v.dtype.kind == "f" else v) for k, v in truth.items()}


def aligned(log_depth, truth):
    off = torch.where(truth["depth"] > 0, log_depth - truth["depth"].clamp_min(1e-3).log(), torch.nan)
    return off - off.detach().flatten(1).nanmedian(1).values[:, None, None]


def average(values, chosen):
    return (values * chosen).sum() / chosen.sum().clamp_min(1e-3)


def by_object(labels, valid):
    counts = [torch.bincount(one[here], minlength=1) for one, here in zip(labels, valid)]
    return torch.stack([count.clamp_min(LEAST).float().reciprocal()[one.clamp(0, len(count) - 1)] * here for one, here, count in zip(labels, valid, counts)])


def lovasz(joined, mine):
    wrong, order = (1 - (2 * joined - 1) * (2 * mine - 1)).sort(1, descending=True)
    mine = mine.gather(1, order)
    both, either = mine.sum(1, keepdim=True) - mine.cumsum(1), mine.sum(1, keepdim=True) + (1 - mine).cumsum(1)
    rise = torch.diff(1 - both / either, dim=1, prepend=torch.zeros_like(mine[:, :1]))
    return (wrong.relu() * rise).sum(1)


def grouping(log_depth, on, where, own_size, rays, labels, valid):
    log_depth, on, where, own_size, rays, labels, valid = [one[::APART, ::APART].flatten(0, 1) for one in (log_depth, on, where, own_size, rays, labels, valid)]
    middles, sizes = said_middles(log_depth, where, own_size, rays)
    middles, sizes, on, labels = middles[valid], sizes[valid], on[valid].sigmoid(), labels[valid]
    bodies, counts = labels[labels > 0].unique(return_counts=True)
    bodies = bodies[counts >= LEAST // APART ** 2]
    bodies = bodies[torch.randperm(len(bodies), device=bodies.device)[:AT_ONCE]]
    if not len(bodies):
        return log_depth.sum() * 0
    mine = (labels == bodies[:, None]).float()
    share = mine / mine.sum(1, keepdim=True)
    joined = on * torch.exp(-0.5 * apart_squared(middles, sizes, share @ middles, share @ sizes) / NEAR ** 2).T
    return lovasz(joined, mine).mean()


def shape_and_place(log_depth, depth, labels, valid):
    shape, place = [], []
    for said, true, whose, here in zip(log_depth, depth, labels, valid & (labels > 0)):
        off = said - true.clamp_min(1e-3).log()
        off, whose = (off - off.detach()[true > 0].median())[here], whose[here]
        counts = torch.bincount(whose, minlength=1)
        total = lambda values: torch.zeros(len(counts), device=values.device).index_add(0, whose, values) / counts.clamp_min(1)
        shape.append(total((off - total(off)[whose]).abs())[counts >= LEAST])
        place.append(total(off)[counts >= LEAST].abs())
    return [torch.cat(one).sum() / max(len(torch.cat(one)), 1) for one in (shape, place)]


def moge_rule():
    rule, lighter = [json.loads((MOGE / f"configs/train/{version}.json").read_text())["loss"][label]["points"] for version, label in (("v2", "A"), ("v1", "synthetic"))]
    for name in rule.keys() & lighter.keys():
        rule[name]["params"] = lighter[name].get("params", {})
    return {k: v | {"params": v.get("params", {})} for k, v in rule.items()}


def point_losses(points, truth, rule):
    total = 0
    for made, true, mask, focal in zip(*[one.split(TOGETHER) for one in (points, truth["points"], (truth["depth"] > 0) & ~truth["new"], truth["focal"] / 2)]):
        for part in rule.values():
            if part["function"] == "affine_invariant_global_loss":
                loss, _, scale, _ = affine_invariant_global_loss(made, true, mask, **part["params"])
            elif part["function"] == "affine_invariant_local_loss":
                loss, _ = affine_invariant_local_loss(made, true, mask, focal, scale.detach(), **part["params"])
            elif part["function"] == "edge_loss":
                loss, _ = edge_loss(made, true, mask)
            else:
                raise ValueError(part["function"])
            total = total + part["weight"] * loss.sum() / len(points)
    return total


def losses(made, truth, taught, rule, aside, depth_held):
    each = 0.5 if "redrawn" in taught else 1
    parts = {"depth": each * point_losses(made["points"], truth, rule)} if made["points"].requires_grad else {}
    if "redrawn" in taught:
        redrawn = F.pad(truth["rays"], (0, 1), value=1.0) * made["redrawn"].exp()[..., None]
        parts["redrawn"] = each * point_losses(redrawn, truth, rule)
    valid = (truth["depth"] > 0) & ~truth["new"] & (truth["labels"] >= 0)
    if "shapes" in taught:
        shape, place = shape_and_place(made["log_depth"], truth["depth"], truth["labels"], valid)
        parts |= {"shapes": aside * shape} | ({"placed": PLACE * aside * place} if "placed" in taught else {})
    if "objects" in taught:
        body = truth["labels"] > 0
        on = by_object(truth["labels"], valid) * body
        parts |= {"on object": aside * average(F.binary_cross_entropy_with_logits(made["on_object"], body.float(), reduction="none"), valid),
                  "where": aside * average((made["where"] - truth["where"]).norm(dim=-1), on),
                  "own size": aside * average((made["own_size"] - truth["own_size"]).abs(), on)}
    if "grouping" in taught:
        parts["grouping"] = aside * torch.stack([grouping(*one) for one in zip(made["log_depth"].detach() if depth_held else made["log_depth"], *[made[k] for k in ("on_object", "where", "own_size")], truth["rays"], truth["labels"], valid)]).mean()
    return parts


@torch.no_grad()
def measured(model, images, batch):
    objects, still, rooms = [], [], isinstance(images, Rooms)
    for start, truth in loader(images, batch):
        truth = {k: v.cuda() for k, v in truth.items()}
        made = model(start.cuda(), truth["rays"], truth["focal"])
        offs = [aligned(made[k], truth) for k in ("log_depth", "redrawn") if k in made]
        for k, labels in enumerate(truth["labels"]):
            place = truth["place"][k].item()
            still.append([place] + [100 * off[k][labels == 0].abs().nanmean().item() for off in offs])
            around = labels[None, None].float()
            edge = (F.max_pool2d(around, 2 * EDGE + 1, 1, EDGE) != -F.max_pool2d(-around, 2 * EDGE + 1, 1, EDGE))[0, 0]
            for body in labels.unique()[labels.unique() > 0]:
                mine = (labels == body) & (truth["depth"][k] > 0)
                if mine.sum() < LEAST:
                    continue
                row = [place, (edge[mine].float().mean() > THIN if rooms else truth["new"][k][mine][0]).item(), mine.sum().item()]
                for off in offs:
                    own = off[k][mine]
                    row += [100 * v.item() for v in (own.abs().mean(), own.median().abs(), (own - own.median()).abs().mean(), (own - own.median()).abs()[edge[mine]].mean())]
                if "objects" in model.taught:
                    owner = made["owner"][k]
                    best = owner[mine][owner[mine] >= 0].mode().values if (owner[mine] >= 0).any() else -2
                    row += [(made["where"][k][mine] - truth["where"][k][mine]).norm(dim=-1).mean().item(), (made["own_size"][k][mine] - truth["own_size"][k][mine]).abs().mean().item(), made["trust"][k][mine].sigmoid().mean().item(), ((owner == best) & mine).sum().item() / ((owner == best) | mine).sum().item()]
                objects.append(row)
    return dict(objects=np.array(objects), still=np.array(still), groups=np.array(GROUPS["rooms" if rooms else "toys"]))


def shown(scores):
    objects = scores["objects"]
    lines = ["still " + " / ".join(f"{v:.2f}%" for v in np.nanmean(scores["still"][:, 1:], 0))]
    for name, chosen in ((name, objects[:, 1] == k) for k, name in enumerate(scores["groups"])):
        names = [f"{k} %" for k in KINDS] + [f"redrawn {k} %" for k in KINDS] + ["where off", "size off", "trust", "outline"]
        lines.append(f"{name} ({chosen.sum()}): " + ", ".join(f"{k} {v:.3f}" for k, v in zip(names, np.nanmean(objects[chosen, 3:], 0))))
    return " | ".join(lines)


def loader(images, batch, **options):
    return torch.utils.data.DataLoader(images, batch, num_workers=6, pin_memory=True, **options)


def train(args):
    if args.data == "rooms":
        images, val = [sorted((ROOMS / split).glob("*.npz")) for split in ("train", "val")]
        images, val = Rooms(images), Rooms(val)
    else:
        names = [n for n in sorted(p.name.split(".")[0] for p in MOVI.glob("*.labels384.npy")) if n not in VAL]
        images, val = Toys([(n, t) for n in names for t in range(FRAMES)]), Toys([(n, t) for n in VAL for t in VAL_FRAMES])
    if args.heart:
        images = val = type(val)(val.images[::len(val) // args.heart][:args.heart])
    torch.manual_seed(args.seed)
    model = OneImage.started(args.start).knowing(args.way).cuda()
    rule = moge_rule()
    kind = lambda name: "new" if name.startswith("objects_head.") else "encoder" if ".backbone." in name else "heads"
    rates = {"new": args.new_lr} if args.frozen else {"heads": args.lr, "encoder": args.lr / 10, "new": args.new_lr}
    for name, weight in model.named_parameters():
        weight.requires_grad_(kind(name) in rates)
    groups = [dict(params=[p for n, p in model.named_parameters() if kind(n) == which], lr=rate) for which, rate in rates.items()]
    optimiser = torch.optim.AdamW(groups)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    print(len(images), "images,", len(val), "val images; taught:", *model.taught, flush=True)
    print("step 0 val:", shown(measured(model, val, args.batch)), flush=True)
    draws = torch.randint(len(images), (args.steps * args.times * args.batch,), generator=torch.Generator().manual_seed(args.seed)).tolist()
    recent, started = [], time.time()
    for turn, (start, truth) in enumerate(loader(images, args.batch, sampler=draws), 1):
        truth = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
        parts = losses(model(start.cuda(non_blocking=True), truth["rays"], truth["focal"]), truth, model.taught, rule, args.aside, args.depth_held)
        (sum(parts.values()) / args.times).backward()
        recent.append({k: v.detach() for k, v in parts.items()})
        if turn % args.times:
            continue
        step = turn // args.times
        pull = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step(); optimiser.zero_grad(); schedule.step()
        recent[-1]["pull"] = pull
        if step % args.every:
            continue
        means = {k: torch.stack([one[k] for one in recent if k in one]).mean().item() for k in recent[-1]}; recent = []
        assert np.isfinite(list(means.values())).all(), means
        seconds, scores = (time.time() - started) / args.every, measured(model, val, args.batch)
        print(f"step {step} loss: " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()) + f" ({seconds:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)\n  val: {shown(scores)}", flush=True)
        np.savez(args.out / f"step{step}.npz", **scores); torch.save(model.state_dict(), args.out / "last.pt")
        started = time.time()


def compared(args):
    first, second = [np.load(path) for path in args.scores]
    a, b = first["objects"], second["objects"]
    assert (a[:, :3] == b[:, :3]).all(), "not the same objects"
    by_place = lambda places, values: np.array([np.nanmean(values[places == place]) for place in np.unique(places[~np.isnan(values)])])
    shift = len(KINDS) * args.redrawn
    lines = {f"{name} {kind}": (a[chosen, 0], a[chosen, 3 + k], b[chosen, 3 + k + shift]) for name, chosen in ((name, a[:, 1] == g) for g, name in enumerate(first["groups"])) for k, kind in enumerate(KINDS)}
    for name, (places, one, two) in (lines | {"still": (first["still"][:, 0], first["still"][:, 1], second["still"][:, 1 + args.redrawn])}).items():
        change = by_place(places, two - one)
        print(f"{name}: {by_place(places, one).mean():.3f}% to {by_place(places, two).mean():.3f}%, change {change.mean():+.3f} +- {change.std(ddof=1) / len(change) ** 0.5:.3f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train"); t.add_argument("--way", choices=WAYS, required=True); t.add_argument("--seed", type=int, default=0); t.add_argument("--data", choices=GROUPS, default="rooms"); t.add_argument("--heart", type=int, help="learn this many images by heart: trained and scored on the same ones"); t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=8, help="images at once"); t.add_argument("--times", type=int, default=4, help="batches added up for one step: MoGe asks for at least 32 images a step"); t.add_argument("--lr", type=float, default=1e-5, help="the most MoGe allows its heads when fine-tuned; its encoder learns at a tenth"); t.add_argument("--new-lr", type=float, default=5e-4, help="the object head, which starts from nothing"); t.add_argument("--start", choices=("moge", "dino"), default="moge", help="MoGe's weights, or its network with only DINOv2's encoder learnt"); t.add_argument("--frozen", action="store_true", help="MoGe stays as it is, only the object head learns"); t.add_argument("--aside", type=float, default=0.1, help="how much the object or shape losses count beside depth's"); t.add_argument("--depth-held", action="store_true", help="the grouping loss teaches the object head only, never the depth directly"); t.add_argument("--every", type=int, default=500); t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare"); c.add_argument("scores", nargs=2, type=Path); c.add_argument("--redrawn", action="store_true", help="the second one's redrawn depth")
    args = p.parse_args()
    {"train": train, "compare": compared}[args.command](args)


if __name__ == "__main__":
    main()
