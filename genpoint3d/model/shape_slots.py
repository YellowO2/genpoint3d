import argparse
import time
from dataclasses import dataclass

import mujoco
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from genpoint3d.inputs.surface import true_mesh
from genpoint3d.model.data import MOVI, SCRATCH, copied_from
from genpoint3d.model.pi4_layers import BLOCKS, Pi4Extended
from genpoint3d.model.world import built, corners

GSO = SCRATCH.parent / "data/gso"
FRAMES, PATCHES, NOTE = 24, 24, 1024
SLOTS, PIECES, LAYERS, WIDTH, HEADS = 32, 8, 6, 256, 8
SAMPLES, MATCH_SAMPLES, MATCH_POINTS, PLACE_POINTS, SEEN_POINTS = 64, 16, 128, 128, 256
FLOOR_HALF, FLOOR_OFF, SEEN_STRIDE = 10.0, 0.02, 4
METRES, SIZE, SIZE_RANGE, FAR = 10.0, 0.5, 5.0, 1.0
WEIGHTS = dict(there=1.0, shape=1.0, place=1.0, seen=1.0, fewer=0.01)
PIECE_SAMPLES = 512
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


def unbent(x, z, high, bend):
    side = torch.where(bend >= 0, 1.0, -1.0)
    angle = (bend.abs() + STRAIGHT) * torch.pi / 2
    x, half, sin, cos = x * side, high / 2, angle.sin(), angle.cos()
    middle = half * cos / sin
    out = x - middle
    at = torch.atan2(z, -out)
    along = (at / angle).clamp(-1, 1) * half
    ring = length(out, z) - half / sin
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
    wide, deep, high, roundness, dilate, taper, bend, hollow = knobs.unbind(-1)
    x, z = unbent(x, z, high, bend)
    inner, half = torch.minimum(wide, deep) / 2, high / 2
    r = roundness * inner
    qx, qy = x.abs() - wide / 2 + r, y.abs() - deep / 2 + r
    flat = length(qx.clamp_min(0), qy.clamp_min(0)) + torch.maximum(qx, qy).clamp_max(0) - r
    top, closed = (taper - 1) * inner, hollow < HAIRLINE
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
        knobs = [share(roundness), share(dilate) * size.amin(-1) / 2, 2 * share(taper), 2 * squashed(bend), share(hollow)]
        return cls(torch.cat([size, torch.stack(knobs, -1)], -1), turn_from_6d(raw[..., 8:14]), raw[..., 14:17], raw[..., 17].sigmoid())

    def picked(self, slots):
        return Shapes(self.knobs[slots], self.turns[slots], self.shifts[slots], self.used[slots])

    def distance(self, points):
        own = torch.einsum("gpsi,gsij->gpsj", points[:, :, None] - self.shifts[:, None], self.turns)
        return superfrustum(own, self.knobs[:, None])

    def surface(self, samples):
        knobs = self.knobs[:, :, None]
        with torch.no_grad():
            size = self.knobs[..., :3] + 2 * self.knobs[..., 4:5]
            area = size.prod(-1, keepdim=True) / size
            face = torch.multinomial(area.flatten(0, 1), samples, replacement=True).view(*area.shape[:2], samples, 1)
            cube = torch.rand(*face.shape[:3], 3, device=size.device) * 2 - 1
            at = cube.scatter(-1, face, cube.gather(-1, face).sign()) * size[:, :, None] / 2
        for _ in range(5):
            at = at.detach().requires_grad_()
            with torch.enable_grad():
                off = superfrustum(at, knobs)
                slope, = torch.autograd.grad(off.sum(), at, retain_graph=True)
            at = at.detach() - off[..., None] * slope / slope.square().sum(-1, keepdim=True).clamp_min(0.1)
        points = (at @ self.turns.transpose(-1, -2) + self.shifts[:, :, None]).flatten(1, 2)
        with torch.no_grad():
            slack = 1e-3 * self.knobs[:, None, :, :3].amax(-1)
            off = self.distance(points)
            own = torch.eye(self.used.shape[1], dtype=bool, device=at.device).repeat_interleave(samples, 0)
            landed = (~own | (off.abs() < slack)).all(-1)
        return points, landed * self.used.repeat_interleave(samples, 1) * (1 - self.used[:, None] * (~own & (off < -slack))).prod(-1)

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


def moved(points, turns, shifts):
    return torch.einsum("gtij,gpj->gtpi", turns, points) + shifts[:, :, None]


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
    spread = np.random.default_rng(0).uniform(-FLOOR_HALF, FLOOR_HALF, (surface.shape[1], 3)) * [1, 1, 0]
    spread[:4] = FLOOR_HALF * np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])
    middle = surface.mean(1)
    turns = np.concatenate([poses[..., :3, :3], np.tile(np.eye(3), (1, FRAMES, 1, 1))])
    shifts = np.concatenate([poses[..., :3, 3] + np.einsum("gtij,gj->gti", poses[..., :3, :3], middle), np.tile(floor_shift, (1, FRAMES, 1))])
    points = np.concatenate([surface - middle[:, None], (spread @ floor_turn.T)[None]])

    camera, some = np.load(MOVI / f"{name}.camera.npz"), slice(SEEN_STRIDE // 2, None, SEEN_STRIDE)
    depth, labels = (np.load(MOVI / f"{name}.{kind}384.npy") for kind in ("depth", "labels"))
    height, width = depth.shape[1:]
    K, to_camera = camera["intrinsics"], np.linalg.inv(camera["extrinsics"])
    x = (copied_from(width, camera["hw"][1])[None, some] - K[:, :1, 2]) / K[:, :1, 0]
    y = (copied_from(height, camera["hw"][0])[None, some] - K[:, 1:2, 2]) / K[:, 1:2, 1]
    x, y = np.broadcast_arrays(x[:, None], y[:, :, None])
    seen = np.stack([x, y, np.ones_like(x)], -1) * depth[:, some, some, None]
    seen = np.einsum("tij,thwj->thwi", to_camera[:, :3, :3], seen) + to_camera[:, None, None, :3, 3]
    on_floor = np.abs((seen - floor_shift) @ floor_turn) < [FLOOR_HALF, FLOOR_HALF, FLOOR_OFF]
    known = (labels[:, some, some] > 0) | on_floor.all(-1)
    truth = dict(points=points, turns=turns, shifts=shifts, seen=seen.reshape(FRAMES, -1, 3), known=known.reshape(FRAMES, -1).astype(float))
    truth = {k: torch.from_numpy(v).float().cuda() for k, v in truth.items()}
    return truth | dict(size=truth["points"].norm(dim=-1).amax(-1))


def nearest_used(away, used):
    near, order = away.sort(-1)
    on = used.expand_as(away).gather(-1, order)
    missed = (1 - on).cumprod(-1)
    before = torch.cat([torch.ones_like(on[..., :1]), missed[..., :-1]], -1)
    return (near * on * before).sum(-1) + missed[..., -1] * (near[..., -1] + FAR)


# box: Shape loss: its surface against the true surface
def shape_error(shapes, points, size, samples=SAMPLES):
    made, shown = shapes.surface(samples)
    back = torch.cdist(made, points, compute_mode="donot_use_mm_for_euclid_dist").amin(-1)
    back = (back * shown).sum(-1) / shown.sum(-1).clamp_min(1e-6)
    return (back + nearest_used(shapes.distance(points).abs(), shapes.used[:, None]).mean(-1)) / size


# box: Place loss: true points moved by its place + turn
def place_error(turns, shifts, truth, groups):
    points = truth["points"][groups, :PLACE_POINTS]
    return (moved(points, turns, shifts) - moved(points, truth["turns"][groups], truth["shifts"][groups])).norm(dim=-1).mean((1, 2))


# box: Seen loss: every seen pixel must land on a shape, at the true depth
def seen_error(said, truth):
    pick = torch.multinomial(truth["known"], SEEN_POINTS, replacement=True)
    seen = truth["seen"].gather(1, pick[..., None].expand(-1, -1, 3))
    own = torch.einsum("tpi,gtij->gtpj", seen, said.turns) - torch.einsum("gti,gtij->gtj", said.shifts, said.turns)[:, :, None]
    away = said.shapes.distance(own.flatten(1, 2)).abs().transpose(0, 1).flatten(1)
    return nearest_used(away, said.shapes.used.flatten()).mean()


# box: Match (Hungarian): each slot to one true group of glued shapes
@torch.no_grad()
def match(said, truth):
    slots, groups = len(said.there), len(truth["points"])
    a, g = (i.flatten() for i in torch.meshgrid(torch.arange(slots, device="cuda"), torch.arange(groups, device="cuda"), indexing="ij"))
    cost = WEIGHTS["shape"] * shape_error(said.shapes.picked(a), truth["points"][g, :MATCH_POINTS], truth["size"][g], MATCH_SAMPLES)
    cost = cost + WEIGHTS["place"] * place_error(said.turns[a], said.shifts[a], truth, g) - WEIGHTS["there"] * said.there[a].sigmoid()
    rows, columns = linear_sum_assignment(cost.view(slots, groups).cpu())
    return torch.from_numpy(rows).cuda(), torch.from_numpy(columns).cuda()


# box: Losses (training only)
def losses(said, truth):
    slots, groups = match(said, truth)
    is_there = torch.zeros_like(said.there)
    is_there[slots] = 1
    mine = Said(said.there[slots], said.shapes.picked(slots), said.turns[slots], said.shifts[slots])
    return dict(there=F.binary_cross_entropy_with_logits(said.there, is_there),
                shape=shape_error(mine.shapes, truth["points"][groups], truth["size"][groups]).mean(),
                place=place_error(mine.turns, mine.shifts, truth, groups).mean(),
                seen=seen_error(mine, truth),
                # box: Fewer shapes: a small cost per shape used
                fewer=mine.shapes.used.sum(-1).mean()), groups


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
        return torch.stack([torch.from_numpy(m.compute_distance(p.cpu().numpy()).numpy()) for m, p in zip(self.meshes, points)]).to(points)[..., None]

    def surface(self, samples):
        some = self.points[:, :samples]
        return some, torch.ones_like(some[..., 0])


def solid(corners, walls):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(corners.astype(np.float32), np.asarray(walls, np.uint32))
    return scene


def zero_check(name):
    truth, meshes = true_groups(name), np.load(MOVI / f"{name}.meshes.npz")
    solids = []
    for asset, scale, turn, points in zip(meshes["asset"], meshes["scale"], meshes["turn"], np.load(MOVI / f"{name}.surface.npy")):
        mesh = true_mesh(str(asset), float(scale), str(GSO))
        solids.append(solid(mesh.vertices @ turn.T - points.mean(0), mesh.faces))
    solids.append(solid(truth["points"][-1, :4].cpu().numpy(), [[0, 1, 2], [0, 2, 3]]))
    order = torch.randperm(len(solids), device="cuda")
    said = Said(torch.full((len(order),), 20.0, device="cuda"), TrueShapes(truth["points"], solids, torch.ones(len(order), 1, device="cuda")).picked(order), truth["turns"][order], truth["shifts"][order])
    made, groups = losses(said, truth)
    print(f"zero check {name}: {len(order)} groups, all matched to themselves: {torch.equal(groups, order)}; " + " ".join(f"{k} {v:.4f}" for k, v in made.items()))


def memorise(names, steps):
    camera = torch.stack([camera_numbers(n) for n in names]).cuda()
    notes = torch.from_numpy(np.stack([np.load(MOVI / f"{n}.pi4motion384.npy") for n in names])).cuda().float().flatten(2, 3)
    truths = [true_groups(n) for n in names]
    model = ShapeSlots().cuda()
    learns = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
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
        torch.cuda.synchronize()
        print(f"step {step} total {total:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in made.items()) + f" grad {size:.2f} {time.time() - begun:.2f}s {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)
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
    args.add_argument("--scene", action="store_true")
    args = args.parse_args()
    torch.manual_seed(0)
    if args.zero:
        for clip in args.clips:
            zero_check(clip)
    else:
        said = memorise(args.clips, args.steps)
        if args.scene:
            load(said[0], -1)
