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

from genpoint3d.inputs.surface import true_mesh
from genpoint3d.model.data import MOVI, SCRATCH, copied_from
from genpoint3d.model.pi4_layers import BLOCKS, Pi4Extended
from genpoint3d.model.world import built, corners

GSO = SCRATCH.parent / "data/gso"
FRAMES, PATCHES, NOTE = 24, 24, 1024
SLOTS, PIECES, LAYERS, WIDTH, HEADS = 32, 8, 6, 256, 8
SAMPLES, FRAME_SAMPLES, FRAME_POINTS = 64, 128, 256
MATCH_STRIDE, MATCH_SAMPLES, MATCH_POINTS, MATCH_TRUTH = 4, 16, 64, 512
SEEN_POINTS, SEEN_STRIDE, RAY_POINTS = 256, 4, 16
FLOOR_RADIUS, FLOOR_OFF, FLOOR_THICK = 10.0, 0.02, 0.1
RATE, WARM_UP = 3e-4, 100
METRES, SIZE, SIZE_RANGE, FAR = 10.0, 0.5, 5.0, 1.0
WEIGHTS = dict(there=1.0, shape=1.0, place=1.0, seen=1.0, free=1.0, fewer=0.01)
PIECE_SAMPLES = 512
CHECK_SHAPES, CHECK_ROUNDS, CHECK_POINTS, CHECK_SAMPLES, CHECK_SPREAD, CHECK_WORST = 16, 25, 256, 16384, 3.0, 0.35
KNOBS, HAIRLINE, STRAIGHT = 8, 0.05, 2e-4
START = torch.tensor([0, 0, 0, 0, -3, 0, 0, -2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 2.0])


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
            area = (area.sum(-1) / area.sum((1, 2))[:, None]).repeat_interleave(samples, 1)
        return points, landed * area * self.used.repeat_interleave(samples, 1) * (1 - self.used[:, None] * (~own & (off < -slack))).prod(-1)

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
        self.there, self.shapes, self.place = head(1), head(PIECES * len(START)), head(9)
        with torch.no_grad():
            self.shapes[-1].bias.copy_(START.repeat(PIECES))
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
        raw = self.shapes(whole).unflatten(-1, (PIECES, -1))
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


def true_groups(name):
    poses, surface, meshes = np.load(MOVI / f"{name}.poses.npy"), np.load(MOVI / f"{name}.surface.npy"), np.load(MOVI / f"{name}.meshes.npz")
    world = np.load(SCRATCH / "cache/movi_motion" / f"{name}.npz")["poses"][0, 0]
    floor_turn = meshes["turn"][0] @ world[:3, :3].T
    floor_shift = poses[0, 0, :3, 3] - floor_turn @ world[:3, 3]
    rng = np.random.default_rng(0)
    out, around = FLOOR_RADIUS * np.sqrt(rng.random(surface.shape[1])), 2 * np.pi * rng.random(surface.shape[1])
    disc = np.stack([out * np.cos(around), out * np.sin(around), np.zeros_like(out)], -1)
    middle = surface.mean(1)

    camera, some = np.load(MOVI / f"{name}.camera.npz"), slice(SEEN_STRIDE // 2, None, SEEN_STRIDE)
    depth, labels = (np.load(MOVI / f"{name}.{kind}384.npy") for kind in ("depth", "labels"))
    height, width = depth.shape[1:]
    K, to_camera = camera["intrinsics"], np.linalg.inv(camera["extrinsics"])
    x = (copied_from(width, camera["hw"][1])[None, some] - K[:, :1, 2]) / K[:, :1, 0]
    y = (copied_from(height, camera["hw"][0])[None, some] - K[:, 1:2, 2]) / K[:, 1:2, 1]
    x, y = np.broadcast_arrays(x[:, None], y[:, :, None])
    seen = np.stack([x, y, np.ones_like(x)], -1) * depth[:, some, some, None]
    seen = np.einsum("tij,thwj->thwi", to_camera[:, :3, :3], seen) + to_camera[:, None, None, :3, 3]
    flat = (seen - floor_shift) @ floor_turn
    on_floor = (np.abs(flat[..., 2]) < FLOOR_OFF) & (np.linalg.norm(flat[..., :2], axis=-1) < FLOOR_RADIUS)
    floor_middle = flat[on_floor].mean(0) * [1, 1, 0]
    on_floor &= np.linalg.norm((flat - floor_middle)[..., :2], axis=-1) < FLOOR_RADIUS
    known = (labels[:, some, some] > 0) | on_floor

    truth = dict(points=np.concatenate([surface - middle[:, None], (disc @ floor_turn.T)[None]]),
                 turns=np.concatenate([poses[..., :3, :3], np.tile(np.eye(3), (1, FRAMES, 1, 1))]),
                 shifts=np.concatenate([poses[..., :3, 3] + np.einsum("gtij,gj->gti", poses[..., :3, :3], middle), np.tile(floor_shift + floor_turn @ floor_middle, (1, FRAMES, 1))]),
                 seen=seen.reshape(FRAMES, -1, 3), known=known.reshape(FRAMES, -1).astype(float), eye=to_camera[:, :3, 3], floor_turn=floor_turn)
    truth = {k: torch.from_numpy(v).float().cuda() for k, v in truth.items()}
    return truth | dict(size=truth["points"].norm(dim=-1).amax(-1))


def nearest_used(away, used):
    near, order = away.sort(-1)
    on = used.expand_as(away).gather(-1, order)
    missed = (1 - on).cumprod(-1)
    before = torch.cat([torch.ones_like(on[..., :1]), missed[..., :-1]], -1)
    return (near * on * before).sum(-1) + missed[..., -1] * (near[..., -1] + FAR)


# box: Shape loss: its surface against the true surface
def shape_error(shapes, skin, turns, true_turns, points, size, frame_samples, frame_points):
    made, shown = skin
    from_true = turns.transpose(-1, -2) @ true_turns
    frames, device = from_true.shape[1], points.device
    some = torch.randint(points.shape[1], (frames, frame_points), device=device)
    asked = torch.einsum("gtij,gtpj->gtpi", from_true, points[:, some])
    onto = nearest_used(shapes.distance(asked.flatten(1, 2)).abs(), shapes.used[:, None]).mean(-1)
    some = torch.randint(made.shape[1], (frames, frame_samples), device=device)
    made, shown = torch.einsum("gtji,gtpj->gtpi", from_true, made[:, some]), shown[:, some]
    with torch.no_grad():
        near = torch.cdist(made, points[:, None], compute_mode="use_mm_for_euclid_dist").argmin(-1)
    back = (made - points[torch.arange(len(points), device=device)[:, None, None], near]).norm(dim=-1)
    return (onto + (back * shown).sum((1, 2)) / shown.sum((1, 2)).clamp_min(1e-6)) / size


# box: Place loss: its centre against the true centre
def place_error(shifts, true_shifts):
    return (shifts - true_shifts).norm(dim=-1).mean(-1)


def distance_in_scene(said, points):
    own = torch.einsum("tpi,gtij->gtpj", points, said.turns) - torch.einsum("gti,gtij->gtj", said.shifts, said.turns)[:, :, None]
    return said.shapes.distance(own.flatten(1, 2)).transpose(0, 1).flatten(1).unflatten(0, points.shape[:2])


# box: Seen loss: every seen pixel must land on a shape, at the true depth
def seen_error(said, truth):
    pick = torch.multinomial(truth["known"], SEEN_POINTS, replacement=True)
    seen, eye, used = truth["seen"].gather(1, pick[..., None].expand(-1, -1, 3)), truth["eye"][:, None], said.shapes.used.flatten()
    on = nearest_used(distance_in_scene(said, seen).abs(), used).mean()
    with torch.no_grad():
        along = (torch.arange(RAY_POINTS, device=seen.device) + torch.rand(*seen.shape[:2], RAY_POINTS, device=seen.device)) / RAY_POINTS
        before = eye[:, :, None] + along[..., None] * (seen - eye)[:, :, None]
        deep = (used * -distance_in_scene(said, before.flatten(1, 2))).amax(-1).unflatten(1, (-1, RAY_POINTS))
        deepest = before.gather(2, deep.argmax(-1)[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
    in_front = (used * (-distance_in_scene(said, deepest)).clamp_min(0)).amax(-1).mean()
    return on, in_front


# box: Match (Hungarian): each slot to one true group of glued shapes
@torch.no_grad()
def match(said, truth):
    slots, groups = len(said.there), len(truth["points"])
    a, g = (i.flatten() for i in torch.meshgrid(torch.arange(slots, device="cuda"), torch.arange(groups, device="cuda"), indexing="ij"))
    made, shown = said.shapes.surface(MATCH_SAMPLES)
    shape = shape_error(said.shapes.picked(a), (made[a], shown[a]), said.turns[a, ::MATCH_STRIDE], truth["turns"][g, ::MATCH_STRIDE], truth["points"][g, :MATCH_TRUTH], truth["size"][g], MATCH_POINTS, MATCH_POINTS)
    cost = WEIGHTS["shape"] * shape + WEIGHTS["place"] * place_error(said.shifts[a], truth["shifts"][g]) - WEIGHTS["there"] * said.there[a].sigmoid()
    rows, columns = linear_sum_assignment(cost.view(slots, groups).cpu())
    return torch.from_numpy(rows).cuda(), torch.from_numpy(columns).cuda()


# box: Losses (training only)
def losses(said, truth):
    slots, groups = match(said, truth)
    is_there = torch.zeros_like(said.there)
    is_there[slots] = 1
    mine = Said(said.there[slots], said.shapes.picked(slots), said.turns[slots], said.shifts[slots])
    seen, free = seen_error(mine, truth)
    shape = shape_error(mine.shapes, mine.shapes.surface(SAMPLES), mine.turns, truth["turns"][groups], truth["points"][groups], truth["size"][groups], FRAME_SAMPLES, FRAME_POINTS)
    return dict(there=F.binary_cross_entropy_with_logits(said.there, is_there), shape=shape.mean(),
                place=place_error(mine.shifts, truth["shifts"][groups]).mean(), seen=seen, free=free,
                # box: Fewer shapes: a small cost per shape used
                fewer=mine.shapes.used.sum(-1).mean()), mine, groups


def turned_since_start(turns):
    return turns @ turns[:, :1].transpose(-1, -2)


@torch.no_grad()
def score(said, truth):
    shapes = replace(said.shapes, used=(said.shapes.used > 0.5).float())
    made, mine, groups = losses(replace(said, shapes=shapes), truth)
    off = turned_since_start(mine.turns).transpose(-1, -2) @ turned_since_start(truth["turns"][groups])
    angle = ((off.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos().rad2deg()
    return dict(place=made["place"], shape=made["shape"], seen=made["seen"], free=made["free"], turning=angle.mean(), there=(said.there > 0).sum().float(), groups=torch.tensor(float(len(groups))))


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
    points: torch.Tensor
    meshes: list
    used: torch.Tensor

    def picked(self, slots):
        return TrueShapes(self.points[slots], [self.meshes[i] for i in slots], self.used[slots])

    def distance(self, points):
        return torch.stack([torch.from_numpy(m.compute_signed_distance(p.cpu().numpy()).numpy()) for m, p in zip(self.meshes, points)]).to(points)[..., None]

    def surface(self, samples):
        return self.points, torch.ones_like(self.points[..., 0])


def solid(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    return scene


def zero_check(name):
    truth, meshes = true_groups(name), np.load(MOVI / f"{name}.meshes.npz")
    floor = trimesh.creation.cylinder(FLOOR_RADIUS, FLOOR_THICK)
    floor.apply_translation([0, 0, -FLOOR_THICK / 2])
    whole = [true_mesh(str(asset), float(scale), str(GSO)).copy() for asset, scale in zip(meshes["asset"], meshes["scale"])] + [floor]
    middles = [*np.load(MOVI / f"{name}.surface.npy").mean(1), np.zeros(3)]
    any_axes = turn_from_6d(torch.randn(len(whole), 6, device="cuda"))
    for mesh, turn, middle, axes in zip(whole, [*meshes["turn"], truth["floor_turn"].cpu().numpy()], middles, any_axes.cpu().numpy()):
        mesh.vertices = (mesh.vertices @ turn.T - middle) @ axes
    order = torch.randperm(len(whole), device="cuda")
    shapes = TrueShapes(truth["points"] @ any_axes, [solid(m) for m in whole], torch.ones(len(whole), 1, device="cuda"))
    said = Said(torch.full((len(whole),), 20.0, device="cuda"), shapes.picked(order), (truth["turns"] @ any_axes[:, None])[order], truth["shifts"][order])
    made, _, groups = losses(said, truth)
    print(f"zero check {name}: {len(order)} groups, all matched to themselves: {torch.equal(groups, order)}; " + printed(made))


@torch.no_grad()
def distance_check():
    short, long, landed = [], [], []
    for _ in range(CHECK_ROUNDS):
        raw = START.cuda() + CHECK_SPREAD * torch.randn(CHECK_SHAPES, 1, len(START), device="cuda")
        raw[0, 0, :KNOBS] = torch.tensor([4.7, 2.0, -7.0, 0, -3, 0, 30, -30])
        shapes = replace(Shapes.said(raw), used=torch.ones(CHECK_SHAPES, 1, device="cuda"))
        made, shown = shapes.surface(CHECK_SAMPLES)
        made = torch.where(shown[..., None] > 0, made, made[torch.arange(CHECK_SHAPES), shown.argmax(-1)][:, None])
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


def memorise(names, steps, every, out):
    out.mkdir(parents=True)
    camera = torch.stack([camera_numbers(n) for n in names]).cuda()
    notes = torch.from_numpy(np.stack([np.load(MOVI / f"{n}.pi4motion384.npy") for n in names])).cuda().float().flatten(2, 3)
    truths = [true_groups(n) for n in names]
    model = ShapeSlots().cuda()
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
    args = args.parse_args()
    torch.manual_seed(0)
    if args.zero:
        distance_check()
        for clip in args.clips:
            zero_check(clip)
    else:
        said = memorise(args.clips, args.steps, args.every, args.out)
        if args.scene:
            load(said[0], -1)
