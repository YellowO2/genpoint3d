# box: One-off test, not in the model: one connected shape of any form as one short list of numbers, read by a shared network as a signed distance
import argparse
import json
import math
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from genpoint3d.model.shape_slots import Shapes, superfrustum

OUT = Path.home() / "outputs/one_code"
NEAR, ANY, SKIN, EDGE = 5000, 3000, 4096, 1.05
LENGTHS, WIDTH, LAYERS = (32, 512), 512, 8
CUT, STEP = 0.1, 0.004
DEVICE = os.environ.get("DEVICE", "cuda")


def tensor(x):
    return torch.tensor(np.array(x, order="C"), dtype=torch.float32)


def polygon(x, y, corners):
    a, b = corners, corners.roll(-1, 0)
    e, w = b - a, torch.stack([x, y], -1)[..., None, :] - a
    t = ((w * e).sum(-1) / e.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    gap = (w - t[..., None] * e).square().sum(-1).amin(-1)
    py = y[..., None]
    crosses = (a[:, 1] > py) != (b[:, 1] > py)
    side = e[:, 0] * w[..., 1] / torch.where(e[:, 1].abs() < 1e-9, 1e-9, e[:, 1]) > w[..., 0]
    odd = (crosses & side).sum(-1) % 2 == 1
    return (gap + 1e-14).sqrt() * torch.where(odd, -1.0, 1.0)


def plate(corners, thick, round_by=0.0):
    corners = tensor(corners)
    def off(p):
        flat, up = polygon(p[..., 0], p[..., 1], corners) + round_by, p[..., 2].abs() - thick / 2 + round_by
        return (flat.clamp_min(0) ** 2 + up.clamp_min(0) ** 2 + 1e-14).sqrt() + torch.maximum(flat, up).clamp_max(0) - round_by
    return off


def spun(half_profile):
    half = np.asarray(half_profile, float)
    whole = tensor(np.concatenate([half, half[::-1] * [-1, 1]]))
    return lambda p: polygon((p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-14).sqrt(), p[..., 2], whole)


def tube(path, radius):
    path = tensor(path)
    a, b = path[:-1], path[1:]
    def off(p):
        w, e = p[..., None, :] - a, b - a
        t = ((w * e).sum(-1) / e.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
        return ((w - t[..., None] * e).square().sum(-1).amin(-1) + 1e-14).sqrt() - radius
    return off


def knob_shape(knobs):
    knobs = tensor(knobs)
    return lambda p: superfrustum(p, knobs.to(p.device))


def box(wide, deep, high):
    return knob_shape([wide, deep, high, 0, 0, 1, 0, 0])


def moved(off, turn, shift):
    turn, shift = tensor(turn), tensor(shift)
    return lambda p: off((p - shift) @ turn)


def joined(one, two, blend=0.0):
    if not blend:
        return lambda p: torch.minimum(one(p), two(p))
    def off(p):
        a, b = one(p), two(p)
        near = (blend - (a - b).abs()).clamp_min(0) / blend
        return torch.minimum(a, b) - near * near * blend / 4
    return off


def cut(one, two):
    return lambda p: torch.maximum(one(p), -two(p))


def slope(off, p):
    p = p.detach().requires_grad_()
    out, = torch.autograd.grad(off(p).sum(), p)
    return out


def onto_skin(off, p, rounds=5):
    for _ in range(rounds):
        way = slope(off, p)
        with torch.no_grad():
            p = p - off(p)[..., None] * way / way.square().sum(-1, keepdim=True).clamp_min(0.25)
    with torch.no_grad():
        return p[off(p).abs() < 2e-4]


def full_skin(off, reach, count, generator, cells=32):
    side = 2 * reach / cells
    line = (torch.arange(cells) + 0.5) * side - reach
    middle = torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1).view(-1, 3)
    with torch.no_grad():
        middle = middle[off(middle).abs() < side * 0.87]
    at = middle[torch.randint(len(middle), (count,), generator=generator)] + (torch.rand(count, 3, generator=generator) - 0.5) * side
    return onto_skin(off, at)


def measured(off, generator, near=NEAR, anywhere=ANY, skin=SKIN):
    at = full_skin(off, EDGE, 15000, generator)
    if len(at) < 9000:
        return None
    ways = F.normalize(slope(off, at), dim=-1)
    spread = torch.tensor([0.005, 0.02, 0.06])[torch.randint(3, (near, 1), generator=generator)]
    close = at[torch.randint(len(at), (near,), generator=generator)] + torch.randn(near, 3, generator=generator) * spread
    ball = F.normalize(torch.randn(anywhere, 3, generator=generator), dim=-1) * torch.rand(anywhere, 1, generator=generator) ** (1 / 3) * EDGE
    points = torch.cat([close, ball])
    with torch.no_grad():
        said = off(points)
    nearest = torch.from_numpy(cKDTree(at.numpy()).query(points.numpy())[0]).float()
    true = torch.where(nearest - said.abs() < 0.02, said.abs(), nearest) * torch.where(said < 0, -1.0, 1.0)
    kept = torch.randperm(len(at), generator=generator)[:skin]
    return torch.cat([points, true[:, None]], 1).numpy(), torch.cat([at[kept], ways[kept]], 1).numpy()


def leaf_outline(teeth=7, long=1.9, wide=0.9, deep=0.11):
    core, toothed = [], []
    for side in (1, -1):
        for i in range(teeth):
            for along, out in ((i, 0.0), (i + 0.8, deep)):
                t = (0.04 + 0.92 * along / teeth)
                t = t if side == 1 else 1 - t
                x, y = (t - 0.5) * long, side * (wide / 2 - deep) * math.sin(math.pi * t) ** 0.8
                core.append((x, y)), toothed.append((x, y + side * out))
        end = side * long / 2
        core.append((end, 0)), toothed.append((end, 0))
    return np.array(core)[::-1], np.array(toothed)[::-1]


def targets():
    core, toothed = leaf_outline()
    legs = [box(0.07, 0.07, 0.8) for _ in range(4)]
    table = box(1.4, 0.9, 0.07)
    for leg, (x, y) in zip(legs, ((1, 1), (1, -1), (-1, 1), (-1, -1))):
        table = joined(table, moved(leg, np.eye(3), (x * 0.62, y * 0.38, -0.42)))
    cup = spun([(0, -0.5), (0.4, -0.5), (0.4, 0.5), (0.34, 0.5), (0.34, -0.43), (0, -0.43)])
    angle = np.linspace(-1.45, 1.45, 24)
    handle = tube(np.stack([0.37 + 0.27 * np.cos(angle), 0 * angle, 0.3 * np.sin(angle)], 1), 0.04)
    mug = joined(cup, cut(handle, knob_shape([0.72, 0.72, 0.9, 1, 0, 1, 0, 0])))
    small = lambda p: p[..., 0].abs() < 9
    core_plate = plate(core, 9)
    return {
        "box": (box(0.9, 0.6, 0.4), small),
        "rod": (knob_shape([0.16, 0.16, 1.8, 1, 0, 1, 0, 0]), small),
        "cone": (knob_shape([0.9, 0.9, 1.1, 1, 0, 0, 0, 0]), small),
        "leaf": (plate(toothed, 0.05), lambda p: (core_plate(p) > 0) & (p[..., 0].abs() < 0.88)),
        "table": (table, lambda p: p[..., 2] < -0.05),
        "mug": (mug, lambda p: (p[..., 0] ** 2 + p[..., 1] ** 2).sqrt() > 0.405),
        "flat_sheet": (box(1.5, 1.0, 0.03), small),
        "bent_sheet": (moved(cut(knob_shape([1.2, 1.2, 1.4, 1, 0, 1, 0, 0.94]), moved(box(4, 4, 4), np.eye(3), (-1.8, 0, 0))), np.eye(3), (0, 0, 0)), small),
    }


def sized(off, thin, generator):
    skin = full_skin(off, 1.3, 20000, generator)
    middle = (skin.amax(0) + skin.amin(0)) / 2
    size = (skin - middle).norm(dim=-1).max().item() * 1.01
    back = lambda p: p * size + middle
    return (lambda p: off(back(p)) / size), (lambda p: thin(back(p)))


class Reader(nn.Module):
    def __init__(self, length, shapes):
        super().__init__()
        self.lists = nn.Parameter(torch.randn(shapes, length) / math.sqrt(length))
        widths = [length + 3 if i == 0 else WIDTH + length + 3 if i == LAYERS // 2 else WIDTH for i in range(LAYERS)]
        self.layers = nn.ModuleList(nn.utils.parametrizations.weight_norm(nn.Linear(w, WIDTH)) for w in widths)
        self.say = nn.Linear(WIDTH, 1)

    def forward(self, lists, points):
        heard = torch.cat([lists[:, None].expand(-1, points.shape[1], -1), points], -1)
        x = heard
        for i, layer in enumerate(self.layers):
            x = layer(torch.cat([x, heard], -1) if i == LAYERS // 2 else x).relu()
        return self.say(x)[..., 0].float().tanh()


def list_loss(said, true):
    side = true.sign()
    return torch.where(true.abs() < CUT, (said - true).abs(), (CUT - side * said).clamp_min(0)).mean(1) / CUT


def off_by(field, points, true, skin, power, slopes=1e-3, cut_at=CUT):
    cut_true = true.clamp(-cut_at, cut_at)
    at, ways = skin.split(3, -1)
    steps = torch.eye(3, device=at.device) * STEP
    around = torch.cat([at + s * step for step in steps for s in (1, -1)], 1)
    said = field(torch.cat([points, around], 1))
    told, around = said[:, :points.shape[1]], said[:, points.shape[1]:].unflatten(1, (3, 2, -1))
    way = (around[:, :, 0] - around[:, :, 1]).transpose(1, 2) / (2 * STEP)
    distance = (told - cut_true).square().mean(1) if power == 2 else CUT * (told - cut_true).abs().mean(1)
    size = (way.square().sum(-1) + 1e-8).sqrt()
    return distance + slopes * (size - 1).square().mean(1) + slopes * (1 - (way * ways).sum(-1) / size.clamp_min(1e-2)).mean(1)


def pool_of(goals):
    generator, spots, inside = torch.Generator().manual_seed(3), [], []
    for g in goals:
        x = measured(g.off, generator, 120000, 60000, 9000)[0]
        spots.append(x[np.argsort(x[:, 3])]), inside.append(int((x[:, 3] < 0).sum()))
        print("spots", g.name, f"inside {np.mean(x[:, 3] < 0):.2f} outside {np.mean(x[:, 3] >= 0):.2f} within .01 of the skin {np.mean(abs(x[:, 3]) < 0.01):.2f} beyond the cut {np.mean(abs(x[:, 3]) > CUT):.2f}", flush=True)
    return torch.from_numpy(np.stack(spots)).to(DEVICE).float(), torch.tensor(inside, device=DEVICE)[:, None]


def train(name, length, goals, pool, inside, steps, each, every):
    torch.manual_seed(0)
    model = Reader(length, len(pool)).to(DEVICE)
    todo = torch.optim.Adam([{"params": [model.lists], "top": 1e-3}, {"params": [p for n, p in model.named_parameters() if n != "lists"], "top": 5e-4}], fused=True)
    began, rows = time.time(), torch.arange(len(pool), device=DEVICE)[:, None]
    print(name, length, f"{len(pool)} shapes, reader {sum(p.numel() for p in model.parameters()) - model.lists.numel():,} numbers", flush=True)
    for step in range(steps + 1):
        for g in todo.param_groups:
            g["lr"] = g["top"] * 0.5 ** (4 * step // (steps + 1))
        at = torch.rand(2, len(pool), each // 2, device=DEVICE)
        spots = torch.cat([at[0] * inside, inside + at[1] * (pool.shape[1] - inside)], 1).long().clamp_max(pool.shape[1] - 1)
        points = pool[rows, spots]
        with torch.autocast("cuda", torch.bfloat16):
            said = model(model.lists, points[..., :3])
        loss = (list_loss(said, points[..., 3]) + 1e-3 * model.lists.norm(dim=1)).mean()
        todo.zero_grad(set_to_none=True)
        loss.backward()
        todo.step()
        if step % every == 0 or step == steps:
            seen = {g.name: g.overlap(said_by(model, code)) for g, code in zip(goals, model.lists.detach())}
            torch.save(model.state_dict(), OUT / f"{name}_{length}.pt")
            print(f"{name} {length} step {step} loss {loss.item():.4f} {time.time() - began:.0f} s {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB | " + " ".join(f"{k} {a:.3f}/{b:.3f}" for k, (a, b) in seen.items()), flush=True)
            if all(seen[n][0] >= 0.98 for n in ("box", "rod", "cone") if n in seen) and all(seen[n][1] >= 0.9 for n in ("leaf", "table") if n in seen):
                print("passed", length, "at step", step, flush=True)
                return


class Goal:
    def __init__(self, name, off, thin, turn, generator, near=60000, cells=128):
        self.name, self.turn = name, turn.float()
        self.off, self.thin = off, thin
        points, skin = measured(off, generator, near, near // 3, 9000)
        self.points = torch.from_numpy(np.concatenate([points[:, :3] @ self.turn.numpy().T, points[:, 3:]], 1)).to(DEVICE).float()
        self.skin = torch.from_numpy(np.concatenate([skin[:, :3] @ self.turn.numpy().T, skin[:, 3:] @ self.turn.numpy().T], 1)).to(DEVICE).float()
        own = torch.from_numpy(skin[:, :3])
        low, high = own.amin(0) - 0.1, own.amax(0) + 0.1
        lines = [low[i] + (torch.arange(cells) + 0.5) / cells * (high[i] - low[i]) for i in range(3)]
        at = torch.stack(torch.meshgrid(*lines, indexing="ij"), -1).view(-1, 3)
        with torch.no_grad():
            self.held, self.where_thin = (off(at) < 0).to(DEVICE), thin(at).to(DEVICE)
        self.at = (at @ self.turn.T).to(DEVICE)
        beside = cKDTree(skin[:, :3]).query(skin[:, :3], 24)[1]
        self.edge = torch.from_numpy((np.einsum("nki,ni->nk", skin[beside][..., 3:], skin[:, 3:]) < 0.75).sum(1) >= 5).to(DEVICE)

    def some(self, count, asked=2048, skins=512):
        i, j = torch.randint(len(self.points), (count, asked), device=DEVICE), torch.randint(len(self.skin), (count, skins), device=DEVICE)
        return self.points[i][..., :3], self.points[i][..., 3], self.skin[j]

    @torch.no_grad()
    def overlap(self, field):
        said = torch.cat([field(x[None])[0] < 0 for x in self.at.split(262144)])
        share = lambda ok: ((said & self.held & ok).sum() / ((said | self.held) & ok).sum().clamp_min(1)).item()
        return share(torch.ones_like(said)), share(self.where_thin)

    @torch.no_grad()
    def score(self, field):
        overlap, thin = self.overlap(field)
        skin = skin_of(field)
        if skin is None:
            return dict(overlap=overlap, thin=thin, skin_off=1.0, edge_off=1.0)
        there = cKDTree(skin).query(self.skin[:, :3].cpu().numpy())[0]
        back = cKDTree(self.skin[:, :3].cpu().numpy()).query(skin[:20000])[0]
        edge = there[self.edge.cpu().numpy()]
        return dict(overlap=overlap, thin=thin, skin_off=float((there.mean() + back.mean()) / 4), edge_off=float(edge.mean() / 2) if len(edge) else 0.0)


@torch.no_grad()
def mesh_of(field, cells=192, reach=1.08):
    line = torch.linspace(-reach, reach, cells, device=DEVICE)
    rows = [field(torch.stack(torch.meshgrid(line[i:i + 8], line, line, indexing="ij"), -1).view(1, -1, 3)).view(-1, cells, cells) for i in range(0, cells, 8)]
    grid = torch.cat(rows).cpu().numpy()
    if grid.min() >= 0 or grid.max() <= 0:
        return None
    corners, faces, _, _ = marching_cubes(grid, 0, spacing=(2 * reach / (cells - 1),) * 3)
    return corners - reach, faces


def skin_of(field, count=60000):
    made = mesh_of(field, 128)
    if made is None:
        return None
    a, b, c = made[0][made[1]].transpose(1, 0, 2)
    area, rng = np.linalg.norm(np.cross(b - a, c - a), axis=1), np.random.default_rng(0)
    i = rng.choice(len(a), count, p=area / area.sum())
    u, v = np.sqrt(rng.random(count))[:, None], rng.random(count)[:, None]
    return ((1 - u) * a[i] + u * (1 - v) * b[i] + u * v * c[i]).astype(np.float32)


def goals_of(names=None):
    goals, generator = [], torch.Generator().manual_seed(1)
    for name, (off, thin) in targets().items():
        if names is None or name in names:
            goals.append(Goal(name, *sized(off, thin, generator), torch.eye(3), generator))
    return goals


def said_by(model, code):
    return lambda p: model(code[None], p.reshape(1, -1, 3))


def fitted(model, goals, code, steps, watch=(), rate=0.005):
    code = code.clone().requires_grad_()
    todo, seen = torch.optim.Adam([code], rate), {}
    for step in range(steps + 1):
        if step in watch:
            seen[step] = [g.overlap(said_by(model, c.detach()))[0] for g, c in zip(goals, code)]
        for group in todo.param_groups:
            group["lr"] = rate * (1 + math.cos(math.pi * step / steps)) / 2
        points, true, skin = (torch.cat(x) for x in zip(*(g.some(1) for g in goals)))
        todo.zero_grad()
        list_loss(model(code, points), true).sum().backward()
        todo.step()
    return code.detach(), seen


def knob_field(raw):
    shapes = Shapes.said(raw)
    return lambda p: shapes.distance(p.reshape(len(raw), -1, 3)).amin(-1)


def knob_fit(goal, raw, steps, power=1, rate=0.03, watch=()):
    raw = raw.clone().requires_grad_()
    todo, seen = torch.optim.Adam([raw], rate), {}
    for step in range(steps + 1):
        if step in watch:
            seen[step] = [goal.overlap(knob_field(raw[i:i + 1].detach()))[0] for i in range(len(raw))]
        for group in todo.param_groups:
            group["lr"] = rate * (1 + math.cos(math.pi * step / steps)) / 2
        points, true, skin = goal.some(len(raw), 1024, 256)
        each = off_by(knob_field(raw), points, true, skin, power, cut_at=9)
        todo.zero_grad()
        each.sum().backward()
        todo.step()
    return raw.detach(), each.detach(), seen


def knob_starts(goal, starts, pieces):
    raw = torch.zeros(starts, pieces, 18, device=DEVICE)
    raw[..., :3] = torch.randn(starts, pieces, 3, device=DEVICE) * 0.6 - (0.0 if pieces == 1 else 0.8)
    raw[..., 3], raw[..., 4], raw[..., 5], raw[..., 7] = torch.randn(starts, pieces, device=DEVICE), -2.0, torch.randn(starts, pieces, device=DEVICE) * 0.5, -1.5
    raw[..., 8:14] = torch.randn(starts, pieces, 6, device=DEVICE)
    inside = goal.points[goal.points[:, 3] < 0][:, :3]
    raw[..., 14:17] = inside[torch.randint(len(inside), (starts, pieces), device=DEVICE)] * (0.3 if pieces == 1 else 1)
    raw[..., 17] = 3
    return raw


def best_knobs(goal, pieces, starts, steps):
    raw, each, _ = knob_fit(goal, knob_starts(goal, starts, pieces), steps)
    best = max(each.argsort()[:4].tolist(), key=lambda i: goal.overlap(knob_field(raw[i:i + 1]))[0])
    return raw[best:best + 1]


def flat(goal_scores):
    return " ".join(f"{k} {v:.3f}" for k, v in goal_scores.items())


def judge(name, models):
    told, kept, goals = json.loads((OUT / "knobs.json").read_text()), torch.load(OUT / "knobs.pt"), goals_of()
    for length in LENGTHS:
        for goal, code in zip(goals, models[length].lists):
            told[goal.name][f"code_{length}"], kept[f"{goal.name}/code_{length}"] = goal.score(said_by(models[length], code)), code.cpu()
    for goal in goals:
        for way, scores in told[goal.name].items():
            print("judged", goal.name, way, flat(scores), flush=True)
    (OUT / f"{name}_scores.json").write_text(json.dumps(told, indent=1))
    torch.save(kept, OUT / f"{name}_kept.pt")
    draw(name, models)


def knobs_for(name):
    torch.set_num_threads(1), torch.manual_seed(0)
    goal = goals_of([name])[0]
    told, kept = {}, {}
    for pieces in (1, 8):
        raw = best_knobs(goal, pieces, 32 if pieces == 1 else 12, 600)
        told[f"knobs_{pieces}"], kept[f"{name}/knobs_{pieces}"] = goal.score(knob_field(raw)), raw
    return name, told, kept


def knobs(workers):
    told, kept, began = {}, {}, time.time()
    os.environ["DEVICE"] = "cpu"
    with get_context("spawn").Pool(workers) as pool:
        for name, scores, raws in pool.imap_unordered(knobs_for, [*targets()]):
            told[name], kept = scores, kept | raws
            print(name, " | ".join(f"{k} {flat(v)}" for k, v in scores.items()), f"{time.time() - began:.0f} s", flush=True)
    (OUT / "knobs.json").write_text(json.dumps(told, indent=1))
    torch.save(kept, OUT / "knobs.pt")


def knob_raw(size, roundness=-4.0, dilate=-6.0, taper=0.0, bend=0.0, turn=(1, 0, 0, 0, 1, 0)):
    wanted = torch.tensor(size).div(0.5).log().div(5)
    return torch.tensor([*(5 * wanted / (1 - wanted ** 2).sqrt()).tolist(), roundness, dilate, taper, bend, -8, *turn, 0, 0, 0, 8.0], device=DEVICE)[None, None]


def goal_of_raw(name, raw):
    shapes = Shapes.said(raw.cpu())
    off = lambda p: shapes.distance(p.reshape(1, -1, 3)).amin(-1).view(p.shape[:-1])
    return Goal(name, off, lambda p: p[..., 0].abs() < 9, torch.eye(3), torch.Generator().manual_seed(2))


def trap_goals():
    flipped = (1, 0, 0, 0, -1, 0)
    ways = {
        "square_to_round": (knob_raw((0.5, 0.5, 1.2)), knob_raw((0.5, 0.5, 1.2), 4.0)),
        "round_to_square": (knob_raw((0.5, 0.5, 1.2), 4.0), knob_raw((0.5, 0.5, 1.2))),
        "cone_up_to_down": (knob_raw((0.9, 0.9, 1.0), 4.0, taper=-5.0), knob_raw((0.9, 0.9, 1.0), 4.0, taper=-5.0, turn=flipped)),
        "bent_left_to_right": (knob_raw((0.2, 0.2, 1.5), 4.0, bend=-1.0), knob_raw((0.2, 0.2, 1.5), 4.0, bend=1.0)),
        "tall_to_flat": (knob_raw((0.3, 0.3, 1.6)), knob_raw((1.3, 1.3, 0.15))),
    }
    return {way: (goal_of_raw(way, start), goal_of_raw(way, end), start) for way, (start, end) in ways.items()}


def traps(models, name):
    watch, told, ways = (0, 25, 50, 100, 200, 400), {}, trap_goals()
    ends = [x[1] for x in ways.values()]
    for way, (_, end, start) in ways.items():
        told[way] = {"knobs": [x[0] for x in knob_fit(end, start, 400, watch=watch)[2].values()]}
    for length, model in models.items():
        lists = model.lists[len(targets()):].unflatten(0, (len(ways), 2))
        for kind, begin in ((f"code_{length}", lists[:, 0]), (f"code_{length}_from_its_own", lists[:, 1])):
            seen = fitted(model, ends, begin, 400, watch)[1]
            for i, way in enumerate(ways):
                told[way][kind] = [x[i] for x in seen.values()]
    for way, lines in told.items():
        for who, line in lines.items():
            print("trap", way, who, " ".join(f"{x:.3f}" for x in line), flush=True)
    goals = goals_of()
    for length, model in models.items():
        codes = model.lists[:len(goals)]
        for i, g in enumerate(goals):
            if g.name in ("box", "cone", "leaf", "table"):
                begin = torch.cat([codes[:i], codes[i + 1:], torch.randn(3, length, device=DEVICE) * codes.std()])
                ends = fitted(model, [g] * 10, begin, 200, (200,))[1][200]
                told[f"reach_{g.name}_{length}"] = ends
                print("reach", length, g.name, "from the other seven", " ".join(f"{x:.3f}" for x in ends[:7]), "| from nothing", " ".join(f"{x:.3f}" for x in ends[7:]), flush=True)
    (OUT / f"{name}_traps.json").write_text(json.dumps(told, indent=1))


def photo(mujoco, corners, faces, eye, size):
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = size, size
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.35] * 3, [0.35] * 3
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=32, height=32)
    spec.worldbody.add_light(pos=[-2, -2, 4], dir=[0.4, 0.5, -0.8], diffuse=[0.5] * 3, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.add_mesh(name="shape", uservert=corners.astype(float).ravel(), userface=faces.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="shape", rgba=[0.45, 0.62, 0.85, 1])
    world = spec.compile()
    state, view = mujoco.MjData(world), mujoco.MjvCamera()
    mujoco.mj_forward(world, state)
    far = math.hypot(*eye)
    view.distance, view.azimuth, view.elevation = far, math.degrees(math.atan2(-eye[1], -eye[0])), -math.degrees(math.asin(eye[2] / far))
    with mujoco.Renderer(world, size, size) as look:
        look.update_scene(state, view)
        return look.render().copy()


def draw(name, models, shown=("leaf", "table", "mug", "box"), size=420):
    import mujoco
    from PIL import Image, ImageDraw
    told, kept = json.loads((OUT / f"{name}_scores.json").read_text()), torch.load(OUT / f"{name}_kept.pt")
    goals = {g.name: g for g in goals_of()}
    ways = ["truth", *(f"code_{n}" for n in LENGTHS), "knobs_1", "knobs_8"]
    titles = ["true", *(f"code, {n} numbers" for n in LENGTHS), "1 knob shape", "8 knob shapes"]
    eyes = {"leaf": (0.4, -1.0, 2.3), "table": (1.5, -2.0, 0.7), "mug": (0.9, -2.1, 1.3), "box": (1.3, -1.8, 1.2)}
    sheet = Image.new("RGB", (size * len(ways), (size + 30) * len(shown) + 30), "white")
    pen = ImageDraw.Draw(sheet)
    for column, title in enumerate(titles):
        pen.text((column * size + 12, 8), title, fill="black", font_size=20)
    for row, which in enumerate(shown):
        goal = goals[which]
        for column, way in enumerate(ways):
            field = (lambda p: goal.off(p.reshape(-1, 3).cpu()).to(DEVICE)[None]) if way == "truth" else said_by(models[int(way.split("_")[1])], kept[f"{goal.name}/{way}"].to(DEVICE)) if way.startswith("code") else knob_field(kept[f"{goal.name}/{way}"].to(DEVICE))
            corners, faces = mesh_of(field)
            top = 30 + row * (size + 30)
            sheet.paste(Image.fromarray(photo(mujoco, corners, faces, eyes[which], size)), (column * size, top))
            said = "" if way == "truth" else ": overlap {overlap:.2f}, thin {thin:.2f}".format(**told[goal.name][way])
            pen.text((column * size + 12, top + size), which + said, fill="black", font_size=18)
    sheet.save(OUT / f"{name}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("todo", choices=("box", "train", "traps", "knobs", "judge"))
    p.add_argument("--name", default="one_code_plain"); p.add_argument("--workers", type=int, default=22)
    p.add_argument("--steps", type=int, default=5000)
    args = p.parse_args()
    print(vars(args), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    if args.todo == "knobs":
        knobs(args.workers)
    if args.todo in ("box", "train"):
        goals = goals_of()
        for g in goals:
            print("truth scored", g.name, flat(g.score(lambda p: g.off(p.reshape(-1, 3).cpu()).to(DEVICE)[None])), flush=True)
        if args.todo == "box":
            train(args.name + "_box", 32, goals[:1], *pool_of(goals[:1]), args.steps, 16384, 250)
            return
        pool = pool_of(goals + [g for start, end, _ in trap_goals().values() for g in (start, end)])
        for length in LENGTHS:
            train(args.name, length, goals, *pool, args.steps, 4096, 500)
    if args.todo in ("traps", "judge"):
        models = {}
        for length in LENGTHS:
            kept = torch.load(OUT / f"{args.name}_{length}.pt")
            models[length] = Reader(length, len(kept["lists"])).to(DEVICE).requires_grad_(False)
            models[length].load_state_dict(kept)
        traps(models, args.name) if args.todo == "traps" else judge(args.name, models)


if __name__ == "__main__":
    main()
