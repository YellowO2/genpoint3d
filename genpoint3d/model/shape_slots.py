import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.optimize import linear_sum_assignment

from genpoint3d.model.data import MOVI, SCRATCH
from genpoint3d.model.pi4_layers import BLOCKS, Pi4Extended
from genpoint3d.model.world import built, corners

SOLIDS = SCRATCH.parent / "data/shape_truth/solid"
FRAMES, PATCHES, NOTE = 24, 24, 1024
SLOTS, LAYERS, WIDTH, HEADS = 32, 6, 256, 8
SURFACE, AROUND, MARGIN = 16384, 100_000, 0.1
FRAME_POINTS, SCORE_POINTS, MATCH_POINTS, MATCH_STRIDE = 512, 4096, 64, 4
FLOOR_RADIUS, FLOOR_THICK = 10.0, 1.0
RATE, WARM_UP = 3e-4, 100
METRES, SIZE, SIZE_RANGE = 10.0, 0.5, 5.0
SHAPE_WEIGHTS = dict(surface=3.2, inside=0.2, overlap=5.0, used=0.02, fewer=1.26)
WEIGHTS = dict(there=1.0, place=1.0, turning=1.0) | SHAPE_WEIGHTS
CLOSE, SOFT, SHARING, WITHIN = 0.05, 1e-3, 0.01, 0.1
OWNS_ENOUGH = 24 / 4096
MOVES = 2.0
PIECE_SAMPLES = 512
CHECK_SHAPES, CHECK_ROUNDS, CHECK_POINTS, CHECK_SAMPLES, CHECK_SPREAD, CHECK_WORST = 16, 25, 256, 16384, 3.0, 0.35
KNOBS, HAIRLINE, STRAIGHT = 8, 0.05, 2e-4
START = torch.tensor([[0, 0, 0, 0, -3, 0, 0, -2, 1, 0, 0, 0, 1, 0, x + more, y + more, z + more, 2.0] for more in (0, 0.1) for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (-0.25, 0.25)])


def turn_from_6d(six):
    a = F.normalize(six[..., :3], dim=-1)
    b = F.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.linalg.cross(a, b)], -1)


def squashed(x):
    return x / (1 + x * x).sqrt()


def share(x):
    return (1 + squashed(x)) / 2


def length(x, y):
    return (x * x + y * y + 1e-12).sqrt()


def arc(high, bend):
    angle = (bend.abs() + STRAIGHT) * torch.pi / 2
    return torch.where(bend >= 0, 1.0, -1.0), angle, high / 2, high / 2 / angle.sin()


def half_width(size, dilate, taper):
    return size[..., 0] / 2 + (taper - 1).clamp_min(0) * size[..., :2].amin(-1) / 2 + dilate


def no_hole(knobs):
    wide, deep, _, _, dilate, taper, _, hollow = knobs.unbind(-1)
    return (hollow < HAIRLINE) | (hollow * taper.clamp_min(1) * torch.minimum(wide, deep) / 2 < dilate)


def bent(points, knobs):
    x, y, z = points.unbind(-1)
    side, angle, half, radius = arc(knobs[..., 2], knobs[..., 6])
    past = z - torch.maximum(torch.minimum(z, half), -half)
    at, out = (z - past) / half * angle, radius + x * side
    return torch.stack([(radius * angle.cos() - out * at.cos() + past * at.sin()) * side, y, out * at.sin() + past * at.cos()], -1)


def unbent(x, z, high, bend):
    side, angle, half, radius = arc(high, bend)
    x, sin, cos = x * side, angle.sin(), angle.cos()
    middle = radius * cos
    out = x - middle
    at = torch.atan2(z, -out)
    along = (at / angle).clamp(-1, 1) * half
    ring = length(out, z) - radius
    over, under = z - half, z + half
    new_x = torch.where(at > angle, over * sin - x * cos, torch.where(at < -angle, -x * cos - under * sin, ring))
    new_z = torch.where(at > angle, half + x * sin + over * cos, torch.where(at < -angle, under * cos - x * sin - half, along))
    return new_x * side, new_z


def polygon_distance(x, z, polygon):
    nearest, inside = torch.full_like(x, torch.inf), True
    for (ax, az), (bx, bz) in zip(polygon, polygon[1:] + polygon[:1]):
        ex, ez, px, pz = bx - ax, bz - az, x - ax, z - az
        t = ((px * ex + pz * ez) / (ex * ex + ez * ez).clamp_min(1e-12)).clamp(0, 1)
        gap = (px - t * ex) ** 2 + (pz - t * ez) ** 2
        nearest = torch.minimum(nearest, gap)
        inside = (ex * pz - ez * px >= 0) & inside
    return (nearest + 1e-12).sqrt() * torch.where(inside, -1.0, 1.0)


def superfrustum(points, knobs):
    x, y, z = points.unbind(-1)
    x, z = unbent(x, z, knobs[..., 2], knobs[..., 6])
    return straight(x, y, z, knobs)


def straight(x, y, z, knobs):
    wide, deep, high, roundness, dilate, taper, _, hollow = knobs.unbind(-1)
    inner, half = torch.minimum(wide, deep) / 2, high / 2
    r = roundness * inner
    qx, qy = x.abs() - wide / 2 + r, y.abs() - deep / 2 + r
    flat = length(qx.clamp_min(0), qy.clamp_min(0)) + torch.maximum(qx, qy).clamp_max(0) - r
    top, closed = (taper - 1) * inner, no_hole(knobs)
    hole_top = torch.where(closed, -3 * inner, -inner + (top + inner) * hollow)
    hole_bottom = torch.where(closed, -3 * inner, -inner * (1 - hollow))
    return polygon_distance(flat, z, [(hole_top, half), (hole_bottom, -half), (torch.zeros_like(half), -half), (top, half)]) - dilate


# box: Shapes: kind + 8 knobs each (size, taper, round, bend)
@dataclass
class Shapes:
    knobs: torch.Tensor
    turns: torch.Tensor
    shifts: torch.Tensor
    used: torch.Tensor

    @classmethod
    def said(cls, raw):
        size = SIZE * (SIZE_RANGE * squashed(raw[..., :3] / SIZE_RANGE)).exp()
        roundness, dilate, taper, bend, hollow = raw[..., 3:KNOBS].unbind(-1)
        dilate, taper = share(dilate) * size.amin(-1) / 2, 2 * share(taper)
        most = torch.atan2(size[..., 2] / 2, half_width(size, dilate, taper)) / (torch.pi / 2)
        knobs = [share(roundness), dilate, taper, squashed(bend) * most, share(hollow)]
        return cls(torch.cat([size, torch.stack(knobs, -1)], -1), turn_from_6d(raw[..., 8:14]), raw[..., 14:17], raw[..., 17].sigmoid())

    def picked(self, slots):
        return Shapes(self.knobs[slots], self.turns[slots], self.shifts[slots], self.used[slots])

    def distance(self, points):
        own = torch.einsum("gpsi,gsij->gpsj", points[:, :, None] - self.shifts[:, None], self.turns)
        return superfrustum(own, self.knobs[:, None])

    def surface(self, samples):
        knobs = self.knobs[:, :, None]
        with torch.no_grad():
            dilate, taper, hollow = self.knobs[..., 4], self.knobs[..., 5], knobs[..., 7]
            inner = self.knobs[..., :2].amin(-1)
            size = self.knobs[..., :3] + 2 * dilate[..., None]
            size[..., :2] += (taper - 1).clamp_min(0)[..., None] * inner[..., None]
            area = size.prod(-1, keepdim=True) / size
            face = torch.multinomial(area.flatten(0, 1), samples, replacement=True).view(*area.shape[:2], samples, 1)
            cube = torch.rand(*face.shape[:3], 3, device=size.device) * 2 - 1
            at = cube.scatter(-1, face, cube.gather(-1, face).sign()) * size[:, :, None] / 2
            in_hole = ~no_hole(knobs) & (torch.rand(at.shape[:-1], device=at.device) < hollow / (1 + hollow))
            hole = (knobs[..., :2] - ((1 - hollow) * inner[..., None])[..., None]) / size[:, :, None, :2]
            at[..., :2] *= torch.where(in_hole[..., None], hole, 1)
        for _ in range(5):
            at = at.detach().requires_grad_()
            with torch.enable_grad():
                off = straight(*at.unbind(-1), knobs)
                slope, = torch.autograd.grad(off.sum(), at, retain_graph=True)
            at = at.detach() - off[..., None] * slope / slope.square().sum(-1, keepdim=True).clamp_min(0.1)
        points = (bent(at, knobs) @ self.turns.transpose(-1, -2) + self.shifts[:, :, None]).flatten(1, 2)
        with torch.no_grad():
            slack = 1e-3 * self.knobs[:, None, :, :3].amax(-1)
            off = self.distance(points)
            own = torch.eye(self.used.shape[1], dtype=bool, device=at.device).repeat_interleave(samples, 0)
            landed = (~own | (off.abs() < slack)).all(-1)
        return points, landed

    @torch.no_grad()
    def pieces(self):
        points = self.surface(PIECE_SAMPLES)[0].unflatten(1, (-1, PIECE_SAMPLES)).cpu().double().numpy()
        return [[corners(p) for p, used in zip(slot, on) if used > 0.5] for slot, on in zip(points, self.used)]


@dataclass
class Said:
    there: torch.Tensor
    shapes: Shapes
    turns: torch.Tensor
    shifts: torch.Tensor


# box: Decoder layer, x 6 layers
class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.see_each_other = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.read_notes = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))

    def forward(self, slots, notes):
        B, T, N, W = slots.shape
        # box: Self-attention / slots see each other
        x = self.norms[0](slots).flatten(1, 2)
        slots = slots + self.see_each_other(x, x, x, need_weights=False)[0].unflatten(1, (T, N))
        # box: Cross-attention / slots read Pi4's notes
        x = self.norms[1](slots).flatten(0, 1)
        slots = slots + self.read_notes(x, notes, notes, need_weights=False)[0].unflatten(0, (B, T))
        # box: Feed-forward
        return slots + self.feed_forward(self.norms[2](slots))


def head(out):
    return nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, out))


class ShapeSlots(nn.Module):
    def __init__(self):
        super().__init__()
        # box: N slot queries
        self.queries = nn.Parameter(torch.randn(SLOTS, WIDTH))
        self.frame = nn.Parameter(torch.randn(FRAMES, 1, WIDTH))
        self.patch = nn.Parameter(torch.randn(PATCHES ** 2, WIDTH))
        self.notes = nn.Sequential(nn.LayerNorm(NOTE), nn.Linear(NOTE, WIDTH))
        self.camera = nn.Linear(9, WIDTH)
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.there, self.shapes, self.place = head(1), head(START.numel()), head(9)
        with torch.no_grad():
            self.shapes[-1].bias.copy_(START.flatten())
            self.place[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 1]))

    def forward(self, notes, camera):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            read = (self.notes(notes) + self.patch + self.camera(camera)[:, :, None]).flatten(0, 1)
            slots = (self.queries + self.frame).expand(len(notes), -1, -1, -1)
            for layer in self.layers:
                slots = layer(slots, read)
        slots = self.norm(slots.float()).transpose(1, 2)
        whole = slots.mean(2)
        # box: Place + turn per frame, for the whole group
        place = self.place(slots)
        turns, shifts = turn_from_6d(place[..., :6]), METRES * place[..., 6:]
        # box: There or not
        there = self.there(whole)[..., 0]
        raw = self.shapes(whole).unflatten(-1, START.shape)
        return [Said(there[b], Shapes.said(raw[b]), turns[b], shifts[b]) for b in range(len(notes))]


# box: Pi4 camera head / where the camera is, every frame
def camera_numbers(name):
    kept = MOVI / f"{name}.pi4camera384.npy"
    if not kept.exists():
        brain = Pi4Extended().cuda().eval()
        seen = torch.from_numpy(np.load(MOVI / f"{name}.pi4enc384.npy")).cuda().float()
        positions = BLOCKS.patch_positions(FRAMES, PATCHES, PATCHES, seen.device)
        with torch.no_grad():
            poses = brain.camera(brain.geometry(seen, positions), positions).double()
        np.save(kept, (torch.linalg.inv(poses[0]) @ poses).float().cpu().numpy())
    poses = torch.from_numpy(np.load(kept))
    return torch.cat([poses[:, :3, 0], poses[:, :3, 1], poses[:, :3, 3]], -1)


def true_solids(name):
    meshes = np.load(MOVI / f"{name}.meshes.npz")
    world = np.load(SCRATCH / "cache/movi_motion" / f"{name}.npz")["poses"][0, 0]
    floor_turn = meshes["turn"][0] @ world[:3, :3].T
    floor = trimesh.creation.cylinder(FLOOR_RADIUS, FLOOR_THICK)
    floor.vertices = (floor.vertices - [0, 0, FLOOR_THICK / 2]) @ floor_turn.T
    solids = []
    for asset, scale, turn, surface in zip(meshes["asset"], meshes["scale"], meshes["turn"], np.load(MOVI / f"{name}.surface.npy")):
        kept = np.load(SOLIDS / f"{asset}.npz")
        solids.append(trimesh.Trimesh(kept["vertices"] * scale @ turn.T - surface.mean(0), kept["faces"], process=False))
    return solids + [floor], floor_turn, world


def raycast(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene


def true_groups(name):
    poses, middle = np.load(MOVI / f"{name}.poses.npy"), np.load(MOVI / f"{name}.surface.npy").mean(1)
    solids, floor_turn, world = true_solids(name)
    rng = np.random.default_rng(0)
    around = []
    for mesh, axes in zip(solids, [np.eye(3)] * (len(solids) - 1) + [floor_turn]):
        own = mesh.vertices @ axes
        low, high = own.min(0), own.max(0)
        margin = MARGIN * (high - low).max()
        around.append((rng.uniform(low - margin, high + margin, (AROUND, 3)) @ axes.T).astype(np.float32))
    truth = dict(points=np.stack([trimesh.sample.sample_surface(mesh, SURFACE, seed=0)[0] for mesh in solids]),
                 around=np.stack(around),
                 inside=np.stack([raycast(mesh).compute_occupancy(at).numpy() for mesh, at in zip(solids, around)]),
                 turns=np.concatenate([poses[..., :3, :3], np.tile(np.eye(3), (1, FRAMES, 1, 1))]),
                 shifts=np.concatenate([poses[..., :3, 3] + np.einsum("gtij,gj->gti", poses[..., :3, :3], middle),
                                        np.tile(poses[0, 0, :3, 3] - floor_turn @ world[:3, 3], (1, FRAMES, 1))]))
    truth = {k: torch.from_numpy(v).float().cuda() for k, v in truth.items()}
    return truth | dict(size=2 * truth["points"].norm(dim=-1).amax(-1))


def filled(off, owns):
    each = (owns[:, None] * (-off / SOFT).sigmoid()).clamp_max(0.9999)
    return 1 - (1 - each).log().sum(-1).exp()


def overlap_share(made, true):
    both = (made * true).sum(-1)
    return both / (made + true - made * true).sum(-1).clamp_min(1)


def ask(pool, groups, some, from_true):
    return torch.einsum("gtij,gtpj->gtpi", from_true, pool[groups[:, None, None], some]).flatten(1, 2)


# box: Shape loss: points on the true surface against its shapes, and points in and around it, solid or air
def shape_errors(shapes, turns, truth, groups, stride, count):
    from_true = turns[:, ::stride].transpose(-1, -2) @ truth["turns"][groups, ::stride]
    size, frames, device = truth["size"][groups][:, None, None], from_true.shape[1], turns.device
    some = torch.randint(SURFACE, (frames, count), device=device)
    off = shapes.distance(ask(truth["points"], groups, some, from_true)) / size
    # box: Each true point goes to its nearest shape
    owned = (-leaked(off) / SHARING).softmax(-1)
    share_owned = owned.mean(1)
    owns = (share_owned > OWNS_ENOUGH).float()
    surface = (owned.detach() * leaked(off)).sum(-1).mean(-1)
    some = torch.randint(AROUND, (frames, count), device=device)
    off = shapes.distance(ask(truth["around"], groups, some, from_true)) / size
    inside = truth["inside"][groups[:, None, None], some].flatten(1)
    crowd = (owns[:, None] * (-(off + CLOSE) / SOFT).sigmoid()).sum(-1)
    return dict(surface=surface,
                inside=-(overlap_share(filled(off, owns), inside) + 1e-6).log(),
                overlap=(crowd - 1).clamp_min(0).mean(-1),
                # box: Used or not: does it own enough of the points
                used=F.binary_cross_entropy(shapes.used, owns, reduction="none").mean(-1),
                # box: Fewer shapes: a small cost per shape's share of the points
                fewer=(share_owned + 0.01).sqrt().mean(-1).square())


def leaked(off):
    return torch.where(off > 0, off, -WITHIN * off)


@torch.no_grad()
def iou(shapes, turns, truth, groups):
    from_true = turns.transpose(-1, -2) @ truth["turns"][groups]
    some = torch.randint(AROUND, (from_true.shape[1], SCORE_POINTS), device=turns.device)
    made = ((shapes.distance(ask(truth["around"], groups, some, from_true)) < 0) & (shapes.used[:, None] > 0.5)).any(-1).float()
    return overlap_share(made, truth["inside"][groups[:, None, None], some].flatten(1))


# box: Place loss: its centre against the true centre
def place_error(shifts, true_shifts):
    return (shifts - true_shifts).norm(dim=-1).mean(-1)


# box: Match (Hungarian): each slot to one true group of glued shapes
@torch.no_grad()
def match(said, truth):
    slots, groups = len(said.there), len(truth["points"])
    a, g = (i.flatten() for i in torch.meshgrid(torch.arange(slots, device="cuda"), torch.arange(groups, device="cuda"), indexing="ij"))
    shape = shape_errors(said.shapes.picked(a), said.turns[a], truth, g, MATCH_STRIDE, MATCH_POINTS)
    cost = sum(SHAPE_WEIGHTS[k] * v for k, v in shape.items()) + WEIGHTS["place"] * place_error(said.shifts[a], truth["shifts"][g]) - WEIGHTS["there"] * said.there[a].sigmoid()
    rows, columns = linear_sum_assignment(cost.view(slots, groups).cpu())
    return torch.from_numpy(rows).cuda(), torch.from_numpy(columns).cuda()


# box: Turn-change loss (training only)
def turned_since_start(turns):
    return turns @ turns[:, :1].transpose(-1, -2)


def turning_error(turns, true_turns):
    off = turned_since_start(turns).transpose(-1, -2) @ turned_since_start(true_turns)
    twist = (off - off.transpose(-1, -2)) / 2
    sin = (twist.square().sum((-1, -2)) / 2 + 1e-12).sqrt()
    cos = (off.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.atan2(sin, cos)


# box: Losses (training only)
def losses(said, truth):
    slots, groups = match(said, truth)
    is_there = torch.zeros_like(said.there)
    is_there[slots] = 1
    mine = Said(said.there[slots], said.shapes.picked(slots), said.turns[slots], said.shifts[slots])
    shape = shape_errors(mine.shapes, mine.turns, truth, groups, 1, FRAME_POINTS)
    return dict(there=F.binary_cross_entropy_with_logits(said.there, is_there), place=place_error(mine.shifts, truth["shifts"][groups]).mean(), turning=turning_error(mine.turns, truth["turns"][groups]).mean()) | {k: v.mean() for k, v in shape.items()}, mine, groups


@torch.no_grad()
def score(said, truth):
    made, mine, groups = losses(said, truth)
    true_turns = truth["turns"][groups]
    each_iou, floor = iou(mine.shapes, mine.turns, truth, groups), groups == len(truth["points"]) - 1
    never_turning = turning_error(torch.eye(3, device="cuda").expand_as(true_turns), true_turns).rad2deg()
    moving = never_turning.amax(-1) > MOVES
    return dict(place=made["place"], iou=each_iou[~floor].mean(), floor_iou=each_iou[floor].mean(), surface=made["surface"], used=(mine.shapes.used > 0.5).sum(-1).float().mean(), turning=turning_error(mine.turns, true_turns)[moving].mean().rad2deg(), never_turning=never_turning[moving].mean(), moving=moving.sum().float(), there=(said.there > 0).sum().float(), groups=torch.tensor(float(len(groups))))


# box: Scene list (code) loads into MuJoCo
@torch.no_grad()
def into_mujoco(said, frame):
    there = (said.there > 0).nonzero()[:, 0]
    pieces = said.shapes.picked(there).pieces()
    paths = np.tile(np.eye(4), (len(there), 1, 1))
    paths[:, :3, :3], paths[:, :3, 3] = said.turns[there, frame].cpu(), said.shifts[there, frame].cpu()
    bodies = [(p, path[None]) for p, path in zip(pieces, paths) if p]
    ground, path = bodies.pop(np.argmax([np.ptp(np.concatenate(p), 0).max() for p, _ in bodies]))
    ground = np.concatenate(ground) @ path[0, :3, :3].T + path[0, :3, 3]
    up = np.linalg.svd(ground - ground.mean(0))[2][2]
    up *= -np.sign(ground.mean(0) @ up)
    return built(bodies, up, (ground @ up).max(), [])


@dataclass
class TrueShapes:
    scenes: list
    used: torch.Tensor

    def picked(self, slots):
        return TrueShapes([self.scenes[i] for i in slots], self.used[slots])

    def distance(self, points):
        return torch.stack([torch.from_numpy(s.compute_signed_distance(p.cpu().numpy()).numpy()) for s, p in zip(self.scenes, points)]).to(points)[..., None]


def zero_check(name):
    truth, solids = true_groups(name), true_solids(name)[0]
    any_axes = turn_from_6d(torch.randn(len(solids), 6, device="cuda"))
    for mesh, axes in zip(solids, any_axes.cpu().numpy()):
        mesh.vertices = mesh.vertices @ axes
    order = torch.randperm(len(solids), device="cuda")
    shapes = TrueShapes([raycast(m) for m in solids], torch.ones(len(solids), 1, device="cuda"))
    said = Said(torch.full((len(solids),), 20.0, device="cuda"), shapes.picked(order), (truth["turns"] @ any_axes[:, None])[order], truth["shifts"][order])
    made, _, groups = losses(said, truth)
    print(f"zero check {name}: {len(order)} groups, all matched to themselves: {torch.equal(groups, order)}; " + printed(made | score(said, truth)))


@torch.no_grad()
def distance_check():
    short, long, landed = [], [], []
    for _ in range(CHECK_ROUNDS):
        raw = START[:1].cuda() + CHECK_SPREAD * torch.randn(CHECK_SHAPES, 1, START.shape[1], device="cuda")
        raw[0, 0, :KNOBS] = torch.tensor([4.7, 2.0, -7.0, 0, -3, 0, 30, -30])
        shapes = replace(Shapes.said(raw), used=torch.ones(CHECK_SHAPES, 1, device="cuda"))
        made, shown = shapes.surface(CHECK_SAMPLES)
        made = torch.where(shown[..., None] > 0, made, made[torch.arange(CHECK_SHAPES), shown.float().argmax(-1)][:, None])
        reach = (made - shapes.shifts).norm(dim=-1).amax(-1)
        asked = shapes.shifts + (2.5 * torch.rand(CHECK_SHAPES, CHECK_POINTS, 3, device="cuda") - 1.25) * reach[:, None, None]
        off = shapes.distance(asked)[..., 0].abs() - torch.cdist(asked, made).amin(-1)
        short.append((-off / reach[:, None]).amax(-1))
        long.append((off / reach[:, None]).amax(-1))
        landed.append((shown > 0).float().mean(-1))
    short, long, landed = torch.cat(short), torch.cat(long), torch.cat(landed)
    print(f"distance check: {len(short)} extreme shapes against the nearest of their own surface, in shares of their reach: too near by at most {short.max():.3f} (half by {short.median():.3f}), too far by at most {long.max():.3f} (half by {long.median():.3f}); samples landed at least {landed.min():.2f}", flush=True)
    assert short.max() < CHECK_WORST


def printed(numbers):
    return " ".join(f"{k} {v:.4f}" for k, v in numbers.items())


def memorise(names, steps, every, out, init):
    out.mkdir(parents=True)
    camera = torch.stack([camera_numbers(n) for n in names]).cuda()
    notes = torch.from_numpy(np.stack([np.load(MOVI / f"{n}.pi4motion384.npy") for n in names])).cuda().float().flatten(2, 3)
    truths = [true_groups(n) for n in names]
    model = ShapeSlots().cuda()
    if init:
        model.load_state_dict(torch.load(init))
    learns = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0)
    warm_up = torch.optim.lr_scheduler.LambdaLR(learns, lambda step: min(1, (step + 1) / WARM_UP))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        torch.cuda.synchronize()
        begun = time.time()
        said = model(notes, camera)
        each = [losses(s, t)[0] for s, t in zip(said, truths)]
        made = {k: torch.stack([e[k] for e in each]).mean() for k in WEIGHTS}
        total = sum(WEIGHTS[k] * v for k, v in made.items())
        learns.zero_grad()
        total.backward()
        size = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        learns.step()
        warm_up.step()
        torch.cuda.synchronize()
        print(f"step {step} total {total:.4f} " + printed(made) + f" grad {size:.2f} {time.time() - begun:.2f}s {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)
        if (step + 1) % every == 0:
            with torch.no_grad():
                each = [score(s, t) for s, t in zip(model(notes, camera), truths)]
            line = f"step {step + 1} " + printed({k: torch.stack([e[k].cpu() for e in each]).mean() for k in each[0]})
            line += " iou per clip " + " ".join(f"{e['iou'].mean():.3f}" for e in each) if len(each) > 1 else ""
            print("score", line, flush=True)
            with open(out / "scores.txt", "a") as kept:
                kept.write(line + "\n")
            torch.save(model.state_dict(), out / f"step{step + 1}.pt")
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M weights")
    return said


def load(said, frame):
    scene = into_mujoco(said, frame)
    print(f"MuJoCo holds {scene.nbody - 1} bodies of {scene.ngeom - 1} shapes; gravity {scene.opt.gravity.round(2)}")
    mujoco.mj_step(scene, mujoco.MjData(scene))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("clips", nargs="+")
    args.add_argument("--zero", action="store_true")
    args.add_argument("--steps", type=int)
    args.add_argument("--every", type=int, default=500)
    args.add_argument("--out", type=Path)
    args.add_argument("--scene", action="store_true")
    args.add_argument("--init", type=Path)
    args = args.parse_args()
    torch.manual_seed(0)
    if args.zero:
        distance_check()
        for clip in args.clips:
            zero_check(clip)
    else:
        said = memorise(args.clips, args.steps, args.every, args.out, args.init)
        if args.scene:
            load(said[0], -1)
