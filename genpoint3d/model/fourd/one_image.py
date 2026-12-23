# box: one image (MoGe-2's model, losses and rates; beside its point head, a head where every pixel says where on its object it is, the pixels gathered into objects)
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
from genpoint3d.model.fourd.data import MOVI, copied_from, held_out

MOGE = Path.home() / "src/MoGe"
ROOMS = Path.home() / "scratch/cache/hypersim384"
sys.path.insert(0, str(MOGE))
from moge.model.v2 import MoGeModel
from moge.train.losses import affine_invariant_global_loss, affine_invariant_local_loss, edge_loss
from moge.test.metrics import boundary_f1
from moge.utils.geometry_torch import recover_focal_shift

WEIGHTS = "microsoft/moge-2-vits-normal"
SIZE = 384
TOKENS = 1800
FRAMES = 24
VAL = [f"f{i:06d}" for i in range(900, 1000)]
VAL_FRAMES = (4, 16)
LEAST = 20
EDGE, RING, STEP = 3, 5, 0.1
MOST_OBJECTS, NEAR, FAR, COARSE, ALONG = 128, 0.1, 2.5, 4, 0.5
TOGETHER = 4
APART, AT_ONCE = 2, 32
SPREAD, THINNEST = 0.05, 0.01
THIN = 0.9
GROUPS = {"toys": ("known", "new"), "rooms": ("thick", "thin")}
KINDS = ("pixels", "distance", "behind", "melted")
WAYS = {"depth": ("depth",), "sharing": ("depth", "objects"), "grouped": ("depth", "objects", "grouping"), "several": ("depth", "several"), "picked": ("depth", "several", "objects", "grouping")}


class OneImage(MoGeModel):
    @classmethod
    def started(cls, start):
        if start == "moge":
            return cls.from_pretrained(WEIGHTS)
        model = cls(**torch.load(hf_hub_download(WEIGHTS, "model.pt"), map_location="cpu", weights_only=True)["model_config"])
        model.init_weights()
        return model

    def knowing(self, way, depths=2):
        self.taught, self.tokens, self.objects_pick = WAYS[way], TOKENS, True
        del self.normal_head, self.mask_head, self.scale_head
        self.neck.register_forward_hook(lambda *passed: setattr(self, "notes", passed[-1]))
        if "objects" in self.taught:
            self.objects_head = deepcopy(self.points_head)
            self.objects_head.output_blocks[-1] = nn.Conv2d(self.points_head.output_blocks[-1].in_channels, 5, 1)
            nn.init.zeros_(self.objects_head.output_blocks[-1].weight); nn.init.zeros_(self.objects_head.output_blocks[-1].bias)
        if "several" in self.taught:
            self.several_head = deepcopy(self.points_head)
            last = self.several_head.output_blocks[-1]
            self.several_head.output_blocks[-1] = nn.Conv2d(last.in_channels, 3 * depths, 1)
            with torch.no_grad():
                weight, bias = [one.view(depths, 3, *one.shape[1:]) for one in (self.several_head.output_blocks[-1].weight, self.several_head.output_blocks[-1].bias)]
                weight.zero_(); bias.zero_()
                weight[:, 0], bias[:, 0], bias[:, 1] = last.weight[2], last.bias[2] + torch.linspace(-SPREAD, SPREAD, depths) * (depths > 1), np.log(SPREAD)
        self.enable_gradient_checkpointing(); self.enable_mixed_precision()
        for head in ("objects_head", "several_head"):
            if hasattr(self, head):
                getattr(self, head).enable_gradient_checkpointing()
        return self

    def forward(self, image, rays, focal):
        points = super().forward(image, self.tokens)["points"].float()
        _, shift = recover_focal_shift(points, focal=focal)
        depth = (points[..., 2] + shift[:, None, None]).clamp_min(1e-3)
        made = dict(points=points, log_depth=depth.log())
        if "several" in self.taught:
            said = F.interpolate(self.several_head(self.notes)[-1].float(), (SIZE, SIZE), mode="bilinear").unflatten(1, (-1, 3))
            made |= dict(depths=(said[:, :, 0].exp() + shift[:, None, None, None]).clamp_min(1e-3).log(), widths=said[:, :, 1].clamp(np.log(THINNEST), 0), chances=said[:, :, 2].log_softmax(1), own_depth=made["log_depth"])
            each = torch.stack([likelihood(one, made) for one in made["depths"].unbind(1)], 1)
            made["log_depth"] = made["depths"].gather(1, each.argmax(1, keepdim=True))[:, 0]
        if "objects" in self.taught:
            said = F.interpolate(self.objects_head(self.notes)[-1].float(), (SIZE, SIZE), mode="bilinear")
            made |= dict(on_object=said[:, 0], where=said[:, 1:4].permute(0, 2, 3, 1), own_size=said[:, 4])
            if not torch.is_grad_enabled():
                depths, chances = (made["depths"], made["chances"]) if "several" in self.taught else (made["log_depth"][:, None], torch.zeros_like(made["log_depth"][:, None]))
                picked, owner = zip(*[picked_by_objects(*one) for one in zip(made["log_depth"], depths, chances, *[made[k] for k in ("on_object", "where", "own_size")], rays)])
                made |= dict(log_depth=torch.stack(picked) if self.objects_pick else made["log_depth"], owner=torch.stack(owner))
        return made


def likelihood(log_depth, made):
    return torch.logsumexp(made["chances"] - (made["depths"] - log_depth[:, None]).abs() / made["widths"].exp() - np.log(2) - made["widths"], 1)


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


def picked_by_objects(log_depth, depths, chances, on, where, own_size, rays):
    middles, sizes = said_middles(log_depth, where, own_size, rays)
    seeds, seed_sizes = object_seeds(middles, sizes, on)
    if not len(seeds):
        return log_depth, torch.full(on.shape, -1, device=on.device)
    apart, owner = apart_squared(middles.flatten(0, 1), sizes.flatten(), seeds, seed_sizes).min(1)
    inside = F.one_hot(owner, len(seeds)).float() * ((on.flatten() > 0) & (apart < (FAR * NEAR) ** 2))[:, None]
    share = inside / inside.sum(0).clamp_min(1)
    seeds, seed_sizes = share.T @ middles.flatten(0, 1), share.T @ sizes.flatten()
    fits = []
    for one, chance in zip(depths, chances):
        middles, sizes = said_middles(one, where, own_size, rays)
        apart, owner = apart_squared(middles.flatten(0, 1), sizes.flatten(), seeds, seed_sizes).min(1)
        fits.append((apart, owner, chance.flatten() - 0.5 * apart / NEAR ** 2))
    apart, owner, score = [torch.stack(one) for one in zip(*fits)]
    best = score.argmax(0, keepdim=True)
    owned = (on.flatten() > 0) & (apart.gather(0, best)[0] < (FAR * NEAR) ** 2)
    return torch.where(owned, depths.flatten(1).gather(0, best)[0], log_depth.flatten()).reshape(on.shape), torch.where(owned, owner.gather(0, best)[0], -1).reshape(on.shape)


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


def losses(made, truth, taught, rule, aside):
    parts = {"depth": point_losses(made["points"], truth, rule)} if made["points"].requires_grad else {}
    if "objects" in taught:
        valid, body = (truth["depth"] > 0) & ~truth["new"] & (truth["labels"] >= 0), truth["labels"] > 0
        on = by_object(truth["labels"], valid) * body
        parts |= {"on object": aside * average(F.binary_cross_entropy_with_logits(made["on_object"], body.float(), reduction="none"), valid),
                  "where": aside * average((made["where"] - truth["where"]).norm(dim=-1), on),
                  "own size": aside * average((made["own_size"] - truth["own_size"]).abs(), on)}
    own = made.get("own_depth", made["log_depth"]).detach()
    true = torch.nan_to_num(own - aligned(own, truth))
    if "several" in taught:
        parts["several"] = average(-likelihood(true, made), truth["depth"] > 0)
    if "grouping" in taught:
        parts["grouping"] = aside * torch.stack([grouping(*one) for one in zip(true, *[made[k] for k in ("on_object", "where", "own_size")], truth["rays"], truth["labels"], valid)]).mean()
    return parts


@torch.no_grad()
def measured(model, images, batch):
    objects, still, rooms = [], [], isinstance(images, Rooms)
    for start, truth in loader(images, batch):
        truth = {k: v.cuda() for k, v in truth.items()}
        made = model(start.cuda(), truth["rays"], truth["focal"])
        offs = aligned(made["log_depth"], truth)
        for k, labels in enumerate(truth["labels"]):
            place = truth["place"][k].item()
            off, depth = offs[k], truth["depth"][k]
            still.append([place, 100 * off[labels == 0].abs().nanmean().item(), 100 * boundary_f1(made["log_depth"][k].exp(), depth.clamp_min(1e-3), depth > 0)])
            around = labels[None, None].float()
            edge = (F.max_pool2d(around, 2 * EDGE + 1, 1, EDGE) != -F.max_pool2d(-around, 2 * EDGE + 1, 1, EDGE))[0, 0]
            for body in labels.unique()[labels.unique() > 0]:
                mine = (labels == body) & (depth > 0)
                if mine.sum() < LEAST:
                    continue
                row = [place, (edge[mine].float().mean() > THIN if rooms else truth["new"][k][mine][0]).item(), mine.sum().item()]
                own, front = off[mine], depth[mine].median()
                behind = (F.max_pool2d(mine[None, None].float(), 2 * RING + 1, 1, RING)[0, 0] > 0) & ~(F.max_pool2d(mine[None, None].float(), 3, 1, 1)[0, 0] > 0) & (depth > front * (1 + STEP))
                step = (depth[behind].median() / front).log()
                kept = 1 + (off[behind].median() - own.median()) / step
                row += [100 * own.abs().mean().item(), 100 * own.median().abs().item()] + ([100 * off[behind].abs().mean().item(), 100 * float(kept < 0.5)] if behind.sum() >= LEAST else [np.nan, np.nan])
                if "objects" in model.taught:
                    owner = made["owner"][k]
                    best = owner[mine][owner[mine] >= 0].mode().values if (owner[mine] >= 0).any() else -2
                    row += [(made["where"][k][mine] - truth["where"][k][mine]).norm(dim=-1).mean().item(), (made["own_size"][k][mine] - truth["own_size"][k][mine]).abs().mean().item(), ((owner == best) & mine).sum().item() / ((owner == best) | mine).sum().item()]
                objects.append(row)
    return dict(objects=np.array(objects), still=np.array(still), groups=np.array(GROUPS["rooms" if rooms else "toys"]))


def shown(scores):
    objects = scores["objects"]
    lines = [f"still {np.nanmean(scores['still'][:, 1]):.2f}%, boundary F1 {np.nanmean(scores['still'][:, 2]):.2f}"]
    for name, chosen in ((name, objects[:, 1] == k) for k, name in enumerate(scores["groups"])):
        names = [f"{k} %" for k in KINDS] + ["where off", "size off", "outline"]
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
    model = OneImage.started(args.start).knowing(args.way, args.depths).cuda()
    model.tokens = args.tokens
    rule = moge_rule()
    kind = lambda name: "new" if name.startswith(("objects_head.", "several_head.")) else "encoder" if ".backbone." in name else "heads"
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
        parts = losses(model(start.cuda(non_blocking=True), truth["rays"], truth["focal"]), truth, model.taught, rule, args.aside)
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


def scored(args):
    model = OneImage.started("moge").knowing(args.way, args.depths).cuda()
    model.tokens = args.tokens
    model.objects_pick = not args.pixels_pick
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    scores = measured(model, Rooms(sorted((ROOMS / "val").glob("*.npz"))), args.batch)
    print(shown(scores)); np.savez(args.out, **scores)


def compared(args):
    first, second = [np.load(path) for path in args.scores]
    a, b = first["objects"], second["objects"]
    assert (a[:, :3] == b[:, :3]).all(), "not the same objects"
    by_place = lambda places, values: np.array([np.nanmean(values[places == place]) for place in np.unique(places[~np.isnan(values)])])
    lines = {f"{name} {kind}": (a[chosen, 0], a[chosen, 3 + k], b[chosen, 3 + k]) for name, chosen in ((name, a[:, 1] == g) for g, name in enumerate(first["groups"])) for k, kind in enumerate(KINDS)}
    for name, (places, one, two) in (lines | {name: (first["still"][:, 0], first["still"][:, k], second["still"][:, k]) for k, name in ((1, "still"), (2, "boundary F1"))}).items():
        change = by_place(places, two - one)
        print(f"{name}: {by_place(places, one).mean():.3f}% to {by_place(places, two).mean():.3f}%, change {change.mean():+.3f} +- {change.std(ddof=1) / len(change) ** 0.5:.3f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train"); t.add_argument("--way", choices=WAYS, required=True); t.add_argument("--seed", type=int, default=0); t.add_argument("--data", choices=GROUPS, default="rooms"); t.add_argument("--heart", type=int, help="learn this many images by heart: trained and scored on the same ones"); t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=8, help="images at once"); t.add_argument("--times", type=int, default=4, help="batches added up for one step: MoGe asks for at least 32 images a step"); t.add_argument("--lr", type=float, default=1e-5, help="the most MoGe allows its heads when fine-tuned; its encoder learns at a tenth"); t.add_argument("--new-lr", type=float, default=5e-4, help="the object head, which starts from nothing"); t.add_argument("--start", choices=("moge", "dino"), default="moge", help="MoGe's weights, or its network with only DINOv2's encoder learnt"); t.add_argument("--frozen", action="store_true", help="MoGe stays as it is, only the object head learns"); t.add_argument("--aside", type=float, default=0.1, help="how much the object losses count beside depth's"); t.add_argument("--every", type=int, default=500); t.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("score"); m.add_argument("--weights", type=Path, required=True); m.add_argument("--way", choices=WAYS, default="depth"); m.add_argument("--batch", type=int, default=4); m.add_argument("--pixels-pick", action="store_true", help="each pixel picks its depth alone, not by its object"); m.add_argument("--out", type=Path, required=True)
    for one in (t, m):
        one.add_argument("--tokens", type=int, default=TOKENS, help="patches the picture is cut into; MoGe learnt with 1200 to 3600")
        one.add_argument("--depths", type=int, default=2, help="how many depths each pixel holds, one of which is picked")
    c = sub.add_parser("compare"); c.add_argument("scores", nargs=2, type=Path)
    args = p.parse_args()
    {"train": train, "score": scored, "compare": compared}[args.command](args)


if __name__ == "__main__":
    main()
