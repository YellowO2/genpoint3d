# box: One-off test, not in the model: one connected shape of any form as one short list of numbers, read by a shared network as a signed distance
import argparse
import itertools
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
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from genpoint3d.model.shape_slots import Shapes, superfrustum

OUT = Path.home() / "outputs/one_code"
NEAR, ANY, SKIN, EDGE = 5000, 3000, 4096, 1.05
TOKEN, LENGTHS = 32, (32, 512)
WIDTH, HEADS, CELLS, PATCH, PLANE = 384, 6, 16, 6, 32
CUT, STEP = 0.1, 0.004
UNSEEN_FROM, JUDGED = 10_000_000, {"made": 24, "unseen": 16}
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


def rough_skin(off, reach, generator, count=400):
    return onto_skin(off, (torch.rand(count, 3, generator=generator) * 2 - 1) * reach)


def full_skin(off, reach, count, generator, cells=32):
    side = 2 * reach / cells
    line = (torch.arange(cells) + 0.5) * side - reach
    middle = torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1).view(-1, 3)
    with torch.no_grad():
        middle = middle[off(middle).abs() < side * 0.87]
    at = middle[torch.randint(len(middle), (count,), generator=generator)] + (torch.rand(count, 3, generator=generator) - 0.5) * side
    return onto_skin(off, at)


def log_uniform(rng, low, high, size=None):
    return np.exp(rng.uniform(np.log(low), np.log(high), size))


def made_knobs(rng):
    size = log_uniform(rng, 0.1, 1, 3) if rng.random() < 0.6 else np.array([*log_uniform(rng, 0.04, 0.15, 2), 1]) if rng.random() < 0.5 else np.array([*log_uniform(rng, 0.4, 1, 2), rng.uniform(0.03, 0.1)])
    if rng.random() < 0.5:
        size[1] = size[0]
    roundness = rng.choice([0, 1, rng.uniform(0, 1)], p=[0.45, 0.4, 0.15])
    taper = 1.0 if rng.random() < 0.6 else rng.choice([0.0, rng.uniform(0, 1.8)])
    dilate = 0.0 if rng.random() < 0.6 else rng.uniform(0.03, 0.5) * size.min()
    size = (size - dilate).clip(0.01)
    hollow = 0.0 if rng.random() < 0.85 else rng.uniform(0.5, 0.85)
    bend = 0.0 if rng.random() < 0.8 else rng.choice([-1, 1]) * rng.uniform(0.2, 0.8) * np.arctan2(size[2] / 2, size[0] / 2 + max(taper - 1, 0) * min(size[:2]) / 2 + dilate) / (np.pi / 2)
    return [*size, roundness, dilate, taper, bend, hollow]


def made_outline(rng):
    if rng.random() < 0.6:
        count = rng.integers(3, 9)
        angle = np.arange(count) * 2 * np.pi / count + rng.uniform(-0.3, 0.3, count) * 2 * np.pi / count
        reach = rng.uniform(0.35, 1, count)
    else:
        angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        reach = np.ones(48) + sum(rng.uniform(0, 0.35) * np.cos(k * angle + rng.uniform(0, 7)) for k in range(1, 5) if rng.random() < 0.6)
        reach = reach.clip(0.25)
    return np.stack([np.cos(angle) * reach, np.sin(angle) * reach * rng.uniform(0.35, 1)], 1) * 0.6


def made_path(rng):
    steps = rng.integers(3, 9)
    way, at, path = rng.normal(size=3), np.zeros(3), [np.zeros(3)]
    for _ in range(steps):
        way = way / np.linalg.norm(way) + rng.normal(size=3) * 0.5
        at = at + way / np.linalg.norm(way) * 0.3
        path.append(at)
    path = np.array(path)
    fine = np.linspace(0, len(path) - 1, 4 * len(path))
    path = np.stack([np.interp(fine, np.arange(len(path)), x) for x in path.T], 1)
    for _ in range(3):
        path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return path - (path.max(0) + path.min(0)) / 2


def made_bowl(rng):
    count = rng.integers(2, 6)
    high = np.sort(rng.uniform(-1, 1, count)) * rng.uniform(0.2, 0.7)
    high += np.arange(count) * 0.05
    wide = rng.uniform(0.15, 0.6, count)
    outer = np.stack([wide, high], 1)
    if rng.random() < 0.5:
        return np.array([[0, high[0]], *outer, [0, high[-1]]])
    wall = rng.uniform(0.04, 0.12)
    inner = outer[::-1] - [wall, 0]
    inner[-1, 1] += wall
    if inner[-1, 1] > inner[0, 1] - 0.05:
        return np.array([[0, high[0]], *outer, [0, high[-1]]])
    return np.array([[0, high[0]], *outer, *inner.clip([0.01, -9], 9), [0, inner[-1, 1]]])


def one_piece(rng):
    kind = rng.choice(4, p=[0.5, 0.22, 0.14, 0.14])
    if kind == 0:
        return knob_shape(made_knobs(rng))
    if kind == 1:
        thick = log_uniform(rng, 0.03, 0.5)
        return plate(made_outline(rng), thick, rng.choice([0, rng.uniform(0, 0.45) * thick]))
    if kind == 2:
        return tube(made_path(rng), log_uniform(rng, 0.025, 0.15))
    return spun(made_bowl(rng))


def made_shape(rng, generator):
    off, carved = one_piece(rng), False
    for _ in range(0 if rng.random() < 0.35 else rng.integers(1, 6)):
        size = log_uniform(rng, 0.35, 1)
        piece, skin = one_piece(rng), rough_skin(off, 1.2, generator)
        own = rough_skin(piece, 1.0, generator)
        if len(skin) < 10 or len(own) < 10:
            return None
        at, mine = skin[rng.integers(len(skin))][None], own[rng.integers(len(own))][None]
        out, inward = slope(off, at)[0].numpy(), -slope(piece, mine)[0].numpy()
        if min(np.linalg.norm(out), np.linalg.norm(inward)) < 0.5:
            return None
        turn = Rotation.align_vectors([out], [inward])[0] * Rotation.from_rotvec(inward / max(np.linalg.norm(inward), 1e-6) * rng.uniform(0, 7)) if rng.random() < 0.6 else Rotation.random(rng=rng)
        turn = turn.as_matrix()
        scaled = lambda p, piece=piece, size=size: piece(p / size) * size
        carving = rng.random() < 0.12
        carved |= carving
        shift = at[0].numpy() - turn @ (mine[0].numpy() * size) - out * rng.uniform(0.02, 0.08)
        placed = moved(scaled, turn, shift)
        off = cut(off, placed) if carving else joined(off, placed, rng.choice([0, rng.uniform(0.03, 0.2)]))
    return off, carved


def whole(off):
    line = torch.linspace(-1.02, 1.02, 56)
    with torch.no_grad():
        held = off(torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1)) < 0.004
    sizes = np.bincount(label(held.numpy(), np.ones((3, 3, 3)))[0].ravel())[1:]
    return len(sizes) > 0 and sizes.max() > 0.995 * sizes.sum()


def centred(off, generator, reach=3.5):
    skin = full_skin(off, reach, 3000, generator)
    if len(skin) < 1500:
        return None
    middle = (skin.amax(0) + skin.amin(0)) / 2
    size = (skin - middle).norm(dim=-1).max().item() * 1.01
    if (skin - middle).abs().max() > reach - 0.3:
        return None
    return lambda p: off(p * size + middle.to(p)) / size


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


def shape_of(seed):
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    while True:
        made = made_shape(rng, generator)
        off = made and centred(made[0], generator)
        if off and (not made[1] or whole(off)):
            return off, generator


def packed(seed):
    torch.set_num_threads(1)
    made = None
    while made is None:
        off, generator = shape_of(seed)
        made = measured(off, generator)
        seed += 1_000_000
    points, skin = made
    return (points * 30000 / 1.2).round().clip(-32000, 32000).astype(np.int16), (skin * 30000 / 1.2).round().astype(np.int16)


def save_goal(name):
    torch.set_num_threads(1)
    which, i = name.split("/")
    off, generator = shape_of(int(i) + UNSEEN_FROM * (which == "unseen"))
    goal = Goal(name, off, lambda p: p[..., 0].abs() < 9, torch.eye(3), generator, 20000, 64)
    torch.save({k: v for k, v in vars(goal).items() if k not in ("off", "thin")}, OUT / f"goals/{which}_{i}.pt")


def saved_goals(which, count):
    goals = []
    for i in range(count):
        goals.append(Goal.__new__(Goal))
        vars(goals[-1]).update(torch.load(OUT / f"goals/{which}_{i}.pt", map_location=DEVICE))
    return goals


def make(count, workers):
    began = time.time()
    (OUT / "goals").mkdir(exist_ok=True)
    points = np.lib.format.open_memmap(OUT / "points.npy", "w+", np.int16, (count, NEAR + ANY, 4))
    skins = np.lib.format.open_memmap(OUT / "skins.npy", "w+", np.int16, (count, SKIN, 6))
    with get_context("spawn").Pool(workers) as pool:
        pool.map(save_goal, [f"{which}/{i}" for which, n in JUDGED.items() for i in range(n)], chunksize=1)
        for i, (p, s) in enumerate(pool.imap(packed, range(count), chunksize=8)):
            points[i], skins[i] = p, s
            if i % 1000 == 0:
                print(f"made {i} {time.time() - began:.0f} s", flush=True)
    points.flush(), skins.flush()
    print(f"made all {count} in {time.time() - began:.0f} s", flush=True)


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


class Block(nn.Module):
    def __init__(self, looks=False):
        super().__init__()
        self.looks = looks
        self.before = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))
        self.ask, self.answer, self.out = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.think = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x, at=None):
        q = self.before[0](x)
        kv = self.before[1](at) if self.looks else q
        split = lambda y: y.unflatten(-1, (HEADS, -1)).transpose(1, 2)
        k, v = self.answer(kv).chunk(2, -1)
        x = x + self.out(F.scaled_dot_product_attention(split(self.ask(q)), split(k), split(v)).transpose(1, 2).flatten(2))
        return x + self.think(self.before[2](x))


def waves(x, bands):
    by = 2.0 ** torch.arange(bands, device=x.device) * torch.pi / 2
    return torch.cat([x, (x[..., None] * by).sin().flatten(-2), (x[..., None] * by).cos().flatten(-2)], -1)


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Linear(3 + 6 * 6 + 3, WIDTH)
        self.gather, self.layers = Block(True), nn.ModuleList(Block() for _ in range(4))
        self.ask = nn.Parameter(torch.randn(LENGTHS[-1] // TOKEN, WIDTH) * 0.02)
        self.answers = nn.ModuleList(Block(i % 2 == 0) for i in range(4))
        self.say = nn.Linear(WIDTH, TOKEN)

    def forward(self, skin):
        at = self.point(torch.cat([waves(skin[..., :3], 6), skin[..., 3:]], -1))
        x = self.gather(at[:, :256], at)
        for layer in self.layers:
            x = layer(x)
        q = self.ask.expand(len(skin), -1, -1)
        for layer in self.answers:
            q = layer(q, x) if layer.looks else layer(q)
        return F.layer_norm(self.say(q), (TOKEN,))


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.hear, self.which = nn.Linear(TOKEN, WIDTH), nn.Parameter(torch.randn(LENGTHS[-1] // TOKEN, WIDTH) * 0.02)
        self.cells = nn.Parameter(torch.randn(3 * CELLS * CELLS, WIDTH) * 0.02)
        self.layers = nn.ModuleList(Block(i % 2 == 0) for i in range(8))
        self.open = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, PLANE * PATCH * PATCH))
        self.smooth = nn.Conv2d(PLANE, PLANE, 3, padding=1)
        self.read = nn.Sequential(nn.Linear(3 * PLANE + 27, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def planes(self, code):
        code = F.layer_norm(code, (TOKEN,)) if code.dtype == torch.float32 else code
        heard = self.hear(code) + self.which[:code.shape[1]]
        x = self.cells.expand(len(code), -1, -1)
        for layer in self.layers:
            x = layer(x, heard) if layer.looks else layer(x)
        x = self.open(x).view(len(code) * 3, CELLS, CELLS, PLANE, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).flatten(4, 5).flatten(2, 3)
        return (x + self.smooth(x)).unflatten(0, (-1, 3)).float()

    def forward(self, planes, points):
        at = torch.stack([points[..., [0, 1]], points[..., [1, 2]], points[..., [2, 0]]], 1) / 1.1
        got = F.grid_sample(planes.flatten(0, 1), at.flatten(0, 1)[:, :, None], align_corners=False, padding_mode="border")[..., 0]
        got = got.unflatten(0, (-1, 3)).flatten(1, 2).transpose(1, 2)
        return self.read(torch.cat([got, waves(points, 4)], -1))[..., 0] / 5


class OneCode(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer, self.reader = Writer(), Reader()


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


def unpacked(x, device):
    return torch.from_numpy(x).to(device).float() * 1.2 / 30000


def a_batch(pool, count, asked=2048, skins=2048, device=DEVICE, rng=np.random.default_rng(0)):
    each = rng.integers(len(pool[0]), size=count)
    some, spots = np.sort(rng.choice(len(pool[0][0]), asked, False)), rng.choice(len(pool[1][0]), skins, False)
    points, skin = unpacked(np.stack([pool[0][i][some] for i in each]), device), unpacked(np.stack([pool[1][i][spots] for i in each]), device)
    return points[..., :3], points[..., 3], skin


def train(name, pool, batch, power, rate, minutes, checks, every=500, settle=1000):
    torch.manual_seed(0)
    model = OneCode().to(DEVICE)
    kept = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99))
    todo = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.0, fused=True)
    began, rng, reads, ending = time.time(), np.random.default_rng(0), [], None
    print(name, f"{len(pool[0])} shapes, reader {sum(p.numel() for p in model.reader.parameters()):,} numbers, batch {batch}, rate {rate}, power {power}", flush=True)
    for step in itertools.count():
        for g in todo.param_groups:
            g["lr"] = rate * min(step / 300, 1) * (1 if ending is None else max(0.02, (ending - step) / settle))
        length = rng.choice(LENGTHS, p=(0.4, 0.6))
        points, true, skin = a_batch(pool, batch, rng=rng)
        with torch.autocast("cuda", torch.bfloat16):
            code = model.writer(skin)[:, :length // TOKEN]
            planes = model.reader.planes(code + torch.randn_like(code) * 0.05)
        loss = off_by(lambda p: model.reader(planes, p), points, true, skin[:, :384], power).mean()
        todo.zero_grad(set_to_none=True)
        loss.backward()
        grown = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(grown), "the loss broke"
        todo.step()
        kept.update_parameters(model)
        if step % every == 0:
            told, codes, seen = checks(kept.module)
            torch.save(kept.module.state_dict(), OUT / f"{name}.pt")
            torch.save(codes, OUT / f"{name}_codes.pt")
            print(f"{name} step {step} loss {loss.item():.6f} {time.time() - began:.0f} s {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB | " + told, flush=True)
            reads.append(np.array(list(seen.values())))
            passed = min(seen[n][0] for n in ("box", "rod", "cone")) >= 0.98 and min(seen[n][1] for n in ("leaf", "table")) >= 0.9
            still = len(reads) > 5 and (np.max(reads[-3:], 0) - np.max(reads[:-3], 0)).max() < 0.01
            if passed or step == ending:
                print("passed" if passed else "settled below the bars", flush=True)
                return
            if ending is None and (still or time.time() - began > 60 * minutes):
                ending = step + settle
                print("flat" if still else "out of time", "so the rate now falls to nothing", flush=True)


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


@torch.no_grad()
def written(model, goals, length):
    with torch.autocast("cuda", torch.bfloat16):
        return model.writer(torch.stack([g.skin[:2048] for g in goals]))[:, :length // TOKEN].float()


def said_by(model, code):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        planes = model.reader.planes(code[None])
    return lambda p: model.reader(planes, p.reshape(1, -1, 3))


def fitted(model, goals, code, steps, watch=(), power=1, rate=0.03):
    code = code.clone().requires_grad_()
    todo, seen = torch.optim.Adam([code], rate), {}
    for step in range(steps + 1):
        if step in watch:
            seen[step] = [g.overlap(said_by(model, c.detach()))[0] for g, c in zip(goals, code)]
        for group in todo.param_groups:
            group["lr"] = rate * (1 + math.cos(math.pi * step / steps)) / 2
        points, true, skin = (torch.cat(x) for x in zip(*(g.some(1) for g in goals)))
        with torch.autocast("cuda", torch.bfloat16):
            planes = model.reader.planes(code)
        todo.zero_grad()
        off_by(lambda p: model.reader(planes, p), points, true, skin, power).sum().backward()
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


def judge(name, model):
    told, kept, goals = json.loads((OUT / "knobs.json").read_text()), torch.load(OUT / "knobs.pt"), goals_of()
    for length in LENGTHS:
        for goal, code in zip(goals, written(model, goals, length)):
            told[goal.name][f"code_{length}"], kept[f"{goal.name}/code_{length}"] = goal.score(said_by(model, code)), code.cpu()
    for goal in goals:
        for way, scores in told[goal.name].items():
            print("judged", goal.name, way, flat(scores), flush=True)
    (OUT / f"{name}_scores.json").write_text(json.dumps(told, indent=1))
    torch.save(kept, OUT / f"{name}_kept.pt")
    draw(name, model)


def knobs_for(name):
    torch.set_num_threads(1), torch.manual_seed(0)
    goal = saved_goals("made", int(name.split("/")[1]) + 1)[-1] if "/" in name else goals_of([name])[0]
    told, kept = {}, {}
    for pieces in (1, 8):
        raw = best_knobs(goal, pieces, 32 if pieces == 1 else 12, 600)
        told[f"knobs_{pieces}"], kept[f"{name}/knobs_{pieces}"] = goal.score(knob_field(raw)), raw
    return name, told, kept


def knobs(workers, made=0):
    told, kept, began = {}, {}, time.time()
    os.environ["DEVICE"] = "cpu"
    with get_context("spawn").Pool(workers) as pool:
        for name, scores, raws in pool.imap_unordered(knobs_for, [*targets()] + [f"made/{i}" for i in range(made)]):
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


def traps(model, name):
    watch, told, ways = (0, 25, 50, 100, 200, 400), {}, trap_goals()
    starts, ends = [x[0] for x in ways.values()], [x[1] for x in ways.values()]
    for way, (_, end, start) in ways.items():
        told[way] = {"knobs": [x[0] for x in knob_fit(end, start, 400, watch=watch)[2].values()]}
    for length in LENGTHS:
        for kind, begin in ((f"code_{length}", starts), (f"code_{length}_from_its_own", ends)):
            seen = fitted(model, ends, written(model, begin, length), 400, watch)[1]
            for i, way in enumerate(ways):
                told[way][kind] = [x[i] for x in seen.values()]
    for way, lines in told.items():
        for who, line in lines.items():
            print("trap", way, who, " ".join(f"{x:.3f}" for x in line), flush=True)
    goals = goals_of()
    for length in LENGTHS:
        codes = written(model, goals, length)
        for i, g in enumerate(goals):
            if g.name in ("box", "cone", "leaf", "table"):
                begin = torch.cat([codes[:i], codes[i + 1:], torch.randn(3, *codes.shape[1:], device=DEVICE)])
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


def draw(name, model, shown=("leaf", "table", "mug", "box"), size=420):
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
            field = (lambda p: goal.off(p.reshape(-1, 3).cpu()).to(DEVICE)[None]) if way == "truth" else said_by(model, kept[f"{goal.name}/{way}"].to(DEVICE)) if way.startswith("code") else knob_field(kept[f"{goal.name}/{way}"].to(DEVICE))
            corners, faces = mesh_of(field)
            top = 30 + row * (size + 30)
            sheet.paste(Image.fromarray(photo(mujoco, corners, faces, eyes[which], size)), (column * size, top))
            said = "" if way == "truth" else ": overlap {overlap:.2f}, thin {thin:.2f}".format(**told[goal.name][way])
            pen.text((column * size + 12, top + size), which + said, fill="black", font_size=18)
    sheet.save(OUT / f"{name}.png")


def checker(goals):
    def told(model):
        lines, codes = [], written(model, goals, LENGTHS[-1])
        for length in LENGTHS:
            got = {g.name: g.overlap(said_by(model, c[:length // TOKEN])) for g, c in zip(goals, codes)}
            lines.append(f"{length}: " + " ".join(f"{k} {a:.3f}/{b:.3f}" for k, (a, b) in got.items()))
        return " | ".join(lines), codes.cpu(), got
    return told


def pool_of_goals(goals):
    pack = lambda x: (x * 30000 / 1.2).round().clip(-32000, 32000).astype(np.int16)
    points, skins, generator = [], [], torch.Generator().manual_seed(3)
    for g in goals:
        p, s = measured(g.off, generator, 40000, 20000, 9000)
        points.append(pack(p)), skins.append(pack(s))
    return points, skins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("todo", choices=("make", "train", "traps", "knobs", "judge"))
    p.add_argument("--name", default="one_code"); p.add_argument("--count", type=int, default=482); p.add_argument("--workers", type=int, default=22)
    p.add_argument("--batch", type=int, default=12); p.add_argument("--power", type=int, default=1)
    p.add_argument("--rate", type=float, default=3e-4); p.add_argument("--minutes", type=float, default=20)
    args = p.parse_args()
    print(vars(args), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    if args.todo == "make":
        make(args.count, args.workers)
    if args.todo == "knobs":
        knobs(args.workers)
    if args.todo == "train":
        goals = goals_of()
        pool = pool_of_goals(goals + [g for start, end, _ in trap_goals().values() for g in (start, end)])
        train(args.name, pool, args.batch, args.power, args.rate, args.minutes, checker(goals))
    if args.todo in ("traps", "judge"):
        model = OneCode().to(DEVICE).eval().requires_grad_(False)
        model.load_state_dict(torch.load(OUT / f"{args.name}.pt"))
        traps(model, args.name) if args.todo == "traps" else judge(args.name, model)


if __name__ == "__main__":
    main()
