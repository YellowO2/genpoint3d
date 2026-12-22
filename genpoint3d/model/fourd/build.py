# stage 3's build box: each object's whole shape, a 64³ distance field in its box, from the frames seen so far: depth and colour fused into the cells, completed by a small network that learned what objects look like (a regression, or a denoiser), skinned with the depth's own 256³ seen side
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cached_property, lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt, label, zoom
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes
import trimesh
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.data.clips import load, split
from genpoint3d.evaluate.shape.hull import hull
from genpoint3d.evaluate.shape.score import score, surface
from genpoint3d.model.fourd.data import COLOURED, KUBRIC_VAL, MOVI, movi_clips

CUBES = Path.home() / "scratch" / "cache" / "gso_cubes"
OBJECT_CUBES = Path.home() / "scratch" / "cache" / "object_cubes"
FOLDERS = {"true": CUBES, "first_sight": OBJECT_CUBES}
LOOKS = Path.home() / "scratch" / "cache" / "build_looks"
BOXES = Path.home() / "scratch" / "cache" / "build_boxes.npz"
BOX_MARGIN = 2.0
GRID, TOKENS = 64, 16
TIME, STEPS = 64, 25
POS_WEIGHT = 5.0
FIELDS = Path.home() / "scratch" / "cache" / "gso_fields64"
RENDERED = Path.home() / "scratch" / "cache" / "build_objects"
EVIDENCE = 10
GEOMETRY = [0, 1, 5, 6, 7, 8, 9]
TRUNCATION = 3.0
MIN_CELLS = 8
MIN_SEEN = 4
BATCH = 8
VAL_PREFIXES = (1, 6, 24)
SCORE_WORKERS = 3
FINE = 256
FITTED = 96


class Clip:
    def __init__(self, name, data):
        self.name = name
        if name.startswith("f"):
            camera = np.load(MOVI / f"{name}.camera.npz")
            self.rgb, self.depth = np.load(MOVI / f"{name}.npy", mmap_mode="r"), np.load(MOVI / f"{name}.depth384.npy", mmap_mode="r")
            H, W = camera["hw"]
            self.K = camera["intrinsics"] * np.array([[self.rgb.shape[2] / W], [self.rgb.shape[1] / H], [1.0]])
            self.in_cam = camera["extrinsics"][None].astype(np.float64) @ np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
            folder = MOVI
        else:
            clip, _ = load(Path(data) / "kubric" / name, "true", "tracking")
            self.rgb, self.depth = clip.frames, clip.depth
            self.K = np.repeat(clip.intrinsics[None], len(clip.frames), 0)
            self.in_cam = clip.world_to_cam[None] @ np.linalg.inv(clip.world_to_cam[0]) @ np.load(KUBRIC_VAL / f"{name}.poses.npy").astype(np.float64)
            folder = KUBRIC_VAL
        self.labels = np.load(folder / f"{name}.labels.npy")
        self.folder = folder
        meshes = np.load(folder / f"{name}.meshes.npz")
        self.assets, self.scales, self.turns = [str(a) for a in meshes["asset"]], meshes["scale"].astype(np.float64), meshes["turn"].astype(np.float64)

    @cached_property
    def looks_and_cells(self):
        return looks(self.folder, self.name, self.labels, len(self.assets))

    @property
    def looks(self):
        return self.looks_and_cells[0]

    @property
    def cells(self):
        return self.looks_and_cells[1]

    @cached_property
    def inner(self):
        return inner_labels(np.load(self.folder / f"{self.name}.labels384.npy"))

    def first_seen(self, b):
        shown = np.flatnonzero(self.cells[b] >= MIN_CELLS)
        return int(shown[0]) if len(shown) else None


class Rendered:
    def __init__(self, path):
        self.path, self.name = path, path.stem
        with np.load(path) as saved:
            self.K = np.repeat(saved["K"][None], len(saved["in_cam"]), 0)
            self.in_cam = saved["in_cam"].astype(np.float64)[None]
            self.assets, self.scales, self.turns = [str(saved["asset"])], np.array([float(saved["size"])]), saved["turn"].astype(np.float64)[None]
            self.box = (saved["center"].astype(np.float64), saved["rotation"].astype(np.float64), float(saved["scale"]))
        self.labels = range(len(self.K))

    def heavy(self):
        return rendered_frames(self.path)

    @property
    def depth(self):
        return self.heavy()[0]

    @property
    def inner(self):
        return self.heavy()[1]

    @property
    def rgb(self):
        return np.broadcast_to(np.zeros((1, 1, 1, 3), np.uint8), (*self.heavy()[1].shape, 3))

    @property
    def field(self):
        return rendered_field(self.path)

    def first_seen(self, b):
        return 0


@lru_cache(maxsize=48)
def rendered_field(path):
    with np.load(path) as saved:
        return np.clip(saved["sdf"].astype(np.float32) / TRUNCATION, -1, 1)


def read_ahead(pool, chosen):
    for c, _, _ in chosen:
        if isinstance(c, Rendered):
            pool.submit(rendered_frames, c.path)
            pool.submit(rendered_field, c.path)


@lru_cache(maxsize=48)
def rendered_frames(path):
    with np.load(path) as saved:
        return saved["depth"], inner_labels(saved["mask"].astype(np.int8))


def rendered(count, held_out):
    paths = sorted(RENDERED.glob("*.npz"))[:count]
    made = [Rendered(p) for p in paths]
    return [(c, 0) for c in made if c.assets[0] not in held_out]


def inner_labels(labels):
    padded = np.pad(labels, ((0, 0), (1, 1), (1, 1)), mode="edge")
    same = (padded[:, :-2, 1:-1] == labels) & (padded[:, 2:, 1:-1] == labels) & (padded[:, 1:-1, :-2] == labels) & (padded[:, 1:-1, 2:] == labels)
    return np.where(same, labels, 0)


def looks(folder, name, labels, bodies):
    path = LOOKS / f"{name}.npz"
    if not path.exists():
        features = np.load(folder / f"{name}.pi4motion384.npy", mmap_mode="r")
        step = labels.shape[1] // features.shape[1]
        small = labels[:, step // 2::step, step // 2::step]
        mean, cells = np.zeros((bodies, len(labels), features.shape[-1]), np.float16), np.zeros((bodies, len(labels)), np.int32)
        for t in range(len(labels)):
            frame = np.asarray(features[t], np.float32)
            for b in range(bodies):
                mine = small[t] == b + 1
                cells[b, t] = (labels[t] == b + 1).sum()
                if mine.any():
                    mean[b, t] = frame[mine].mean(0)
        LOOKS.mkdir(parents=True, exist_ok=True)
        unfinished = LOOKS / f".{name}.npz"
        with open(unfinished, "wb") as f:
            np.savez(f, mean=mean, cells=cells)
        unfinished.rename(path)
    saved = np.load(path)
    return saved["mean"], saved["cells"]


def key(clip, b, boxes):
    return clip.assets[b] if boxes == "true" else f"{clip.name}_{b}"


def made_keys(boxes):
    return {p.stem for p in FOLDERS[boxes].glob("*.npz")}


def cube(path):
    saved = np.load(path)
    return {"box": (saved["center"], saved["rotation"], float(saved["scale"]))}


CENTRES = (torch.stack(torch.meshgrid(*[torch.arange(GRID)] * 3, indexing="ij"), -1).reshape(-1, 3).float() + 0.5) / GRID - 0.5


def fused(clip, b, frames, box):
    centre, rotation, scale = box
    local = ((CENTRES.double() / scale) @ torch.from_numpy(rotation).T + torch.from_numpy(centre)) * clip.scales[b] @ torch.from_numpy(clip.turns[b]).T
    tau = TRUNCATION * clip.scales[b] / scale / GRID
    poses = torch.from_numpy(clip.in_cam[b, frames]).float().cuda()
    cam = (poses[:, :3, :3] @ local.float().cuda().T + poses[:, :3, 3:]).transpose(1, 2)
    K = torch.from_numpy(clip.K[frames]).float().cuda()
    z = cam[..., 2]
    u = K[:, None, 0, 0] * cam[..., 0] / z + K[:, None, 0, 2]
    v = K[:, None, 1, 1] * cam[..., 1] / z + K[:, None, 1, 2]
    depth = torch.from_numpy(np.asarray(clip.depth[frames], np.float32)).cuda()
    H, W = depth.shape[1:]
    inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui, vi = u.long().clamp(0, W - 1), v.long().clamp(0, H - 1)
    seen = torch.arange(len(frames), device="cuda")[:, None]
    d = depth[seen, vi, ui]
    labels = torch.from_numpy(clip.inner[frames]).cuda()
    mine = labels[seen, vi * labels.shape[1] // H, ui * labels.shape[2] // W] == b + 1
    gap = d - z
    valid = inside & (d > 0) & ((gap > tau) | (mine & (gap > -tau)))
    surface = valid & mine & (gap.abs() < tau)
    colour = torch.from_numpy(np.asarray(clip.rgb[frames])).cuda()[seen, vi, ui].float() / 255
    weight, near = valid.sum(0).float(), surface.sum(0).float()
    signed = ((gap / tau).clamp(-1, 1) * valid).sum(0) / weight.clamp(min=1)
    painted = (colour * surface[..., None]).sum(0) / near.clamp(min=1)[:, None]
    grid = torch.cat([signed[:, None], torch.log1p(weight)[:, None], painted, (near > 0).float()[:, None], points_in_cells(clip, b, frames, box, depth, labels, K)], 1)
    return grid.T.reshape(EVIDENCE, GRID, GRID, GRID)


def points_in_cells(clip, b, frames, box, depth, labels, K):
    centre, rotation, scale = box
    H, W = depth.shape[1:]
    mine = labels[:, torch.arange(H, device="cuda")[:, None] * labels.shape[1] // H, torch.arange(W, device="cuda")[None] * labels.shape[2] // W] == b + 1
    t, v, u = torch.nonzero(mine & (depth > 0), as_tuple=True)
    z = depth[t, v, u]
    cam = torch.stack([(u + 0.5 - K[t, 0, 2]) * z / K[t, 0, 0], (v + 0.5 - K[t, 1, 2]) * z / K[t, 1, 1], z], 1)
    back = torch.linalg.inv(torch.from_numpy(clip.in_cam[b, frames]).float().cuda())[t]
    local = (back[:, :3, :3] @ cam[:, :, None])[..., 0] + back[:, :3, 3]
    turn = torch.from_numpy(clip.turns[b]).float().cuda()
    at = (((local @ turn / clip.scales[b] - torch.from_numpy(centre).float().cuda()) @ torch.from_numpy(rotation).float().cuda()) * scale + 0.5) * GRID
    cell = at.floor().long()
    inside = ((cell >= 0) & (cell < GRID)).all(1)
    cell, offset = cell[inside], (at - at.floor() - 0.5)[inside]
    index = (cell[:, 0] * GRID + cell[:, 1]) * GRID + cell[:, 2]
    count = torch.zeros(GRID ** 3, device="cuda").index_add_(0, index, torch.ones(len(index), device="cuda"))
    where = torch.zeros(GRID ** 3, 3, device="cuda").index_add_(0, index, offset)
    return torch.cat([torch.log1p(count)[:, None], where / count.clamp(min=1)[:, None]], 1)


def look(clip, b, frames):
    counts = torch.from_numpy(clip.cells[b, frames]).float()
    return (torch.from_numpy(clip.looks[b, frames].astype(np.float32)) * counts[:, None]).sum(0) / counts.sum().clamp(min=1)


class Build(nn.Module):
    def __init__(self, flow=False, filled=False, width=256, layers=6, heads=8):
        super().__init__()
        self.flow = flow
        self.filled = filled
        self.stem = nn.Sequential(nn.Conv3d(len(GEOMETRY) + flow, 32, 3, padding=1), nn.GELU())
        self.down_half = nn.Sequential(nn.Conv3d(32, 64, 2, stride=2), nn.GELU(), nn.Conv3d(64, 64, 3, padding=1), nn.GELU())
        self.down_quarter = nn.Conv3d(64, width, 2, stride=2)
        self.where = nn.Parameter(torch.randn(1, TOKENS ** 3, width) * 0.02)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers)
        self.up_half = nn.ConvTranspose3d(width, 64, 2, stride=2)
        self.mix_half = nn.Sequential(nn.Conv3d(128, 64, 3, padding=1), nn.GELU())
        self.up_full = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.mix_full = nn.Sequential(nn.Conv3d(64, 64, 3, padding=1), nn.GELU(), nn.Conv3d(64, 1, 1))
        if flow:
            self.time = nn.Sequential(nn.Linear(TIME, width), nn.GELU(), nn.Linear(width, width))
            self.time_at = nn.ModuleDict({k: nn.Linear(width, c) for k, c in (("at_full", 32), ("at_half", 64), ("at_up_half", 64), ("at_up_full", 32))})

    def forward(self, evidence, noisy=None, t=None):
        x = evidence[:, GEOMETRY]
        if self.flow:
            x = torch.cat([x, noisy[:, None]], 1)
            when = self.time(clock(t))
            at = {k: f(when)[:, :, None, None, None] for k, f in self.time_at.items()}
        full = self.stem(x) + (at["at_full"] if self.flow else 0)
        half = self.down_half(full) + (at["at_half"] if self.flow else 0)
        x = self.down_quarter(half).flatten(2).transpose(1, 2) + self.where
        x = self.blocks(torch.cat([when[:, None], x], 1))[:, 1:] if self.flow else self.blocks(x)
        x = x.transpose(1, 2).reshape(len(x), -1, TOKENS, TOKENS, TOKENS)
        x = self.mix_half(torch.cat([self.up_half(x) + (at["at_up_half"] if self.flow else 0), half], 1))
        return self.mix_full(torch.cat([self.up_full(x) + (at["at_up_full"] if self.flow else 0), full], 1))[:, 0]


def clock(t):
    rates = torch.exp(torch.arange(TIME // 2, device=t.device) * (-np.log(1000.0) / (TIME // 2)))
    angles = 1000 * t[:, None] * rates
    return torch.cat([angles.sin(), angles.cos()], 1)


def true_field(name, asset, box):
    path = FIELDS / f"{name}.npy"
    if not path.exists():
        import open3d as o3d
        mesh = np.load(COLOURED / f"{asset}.npz")
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(mesh["vertices"].astype(np.float32)), o3d.core.Tensor(mesh["faces"].astype(np.uint32)))
        centre, rotation, scale = box
        where = ((CENTRES.double().numpy() / scale) @ rotation.T + centre).astype(np.float32)
        gap = scene.compute_signed_distance(o3d.core.Tensor(where)).numpy() * scale * GRID / TRUNCATION
        FIELDS.mkdir(parents=True, exist_ok=True)
        unfinished = FIELDS / f".{name}.npy"
        np.save(unfinished, np.clip(gap, -1, 1).reshape(GRID, GRID, GRID).astype(np.float16))
        unfinished.rename(path)
    return np.load(path)


class Targets:
    def __init__(self, boxes, pairs):
        self.boxes = boxes
        self.cubes = {k: cube(FOLDERS[boxes] / f"{k}.npz") for k in {key(c, b, boxes) for c, b in pairs if not isinstance(c, Rendered)}}

    def box(self, clip, b):
        return clip.box if isinstance(clip, Rendered) else self.cubes[key(clip, b, self.boxes)]["box"]

    def fields(self, pairs):
        return torch.stack([torch.from_numpy(c.field if isinstance(c, Rendered) else true_field(key(c, b, self.boxes), c.assets[b], self.box(c, b)).astype(np.float32)) for c, b in pairs]).cuda()


def inputs(chosen, targets):
    return torch.stack([fused(c, b, frames, targets.box(c, b)) for c, b, frames in chosen])


def losses(model, chosen, targets):
    evidence = inputs(chosen, targets)
    wanted = targets.fields([(c, b) for c, b, _ in chosen])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.flow:
            t = torch.rand(len(chosen), device="cuda")
            noise = torch.randn_like(wanted)
            velocity = model(evidence, (1 - t[:, None, None, None]) * wanted + t[:, None, None, None] * noise, t)
            return (velocity.float() - (noise - wanted)).pow(2).mean(), wanted
        made = model(evidence)
    if model.filled:
        return F.binary_cross_entropy_with_logits(made.float(), (wanted < 0).float(), pos_weight=torch.tensor(POS_WEIGHT, device="cuda")), wanted
    return (made.float() - wanted).abs().mean(), wanted


@torch.no_grad()
def shaped(model, evidence, steps=STEPS):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.filled:
            return -torch.tanh(model(evidence).float() / 2)
        if not model.flow:
            return model(evidence).float()
        x = torch.randn(len(evidence), GRID, GRID, GRID, device="cuda")
        for i in range(steps, 0, -1):
            t = torch.full((len(evidence),), i / steps, device="cuda")
            x = x - model(evidence, x, t).float() / steps
    return x


def objects(clips, keys, boxes, held_out=frozenset()):
    return [(c, b) for c in clips for b in range(len(c.assets)) if key(c, b, boxes) in keys and c.assets[b] not in held_out and c.first_seen(b) is not None]


def prefix(clip, b, k):
    first = clip.first_seen(b)
    return list(range(first, min(first + k, len(clip.labels))))


def drawn(every, count, rng):
    chosen = []
    for i in rng.integers(len(every), size=count):
        c, b = every[i]
        chosen.append((c, b, prefix(c, b, int(rng.integers(1, len(c.labels) + 1)))))
    return chosen


@torch.no_grad()
def checked(model, val, targets, prefixes=VAL_PREFIXES, steps=STEPS):
    result = {}
    for k in prefixes:
        ious, errors = [], []
        for i in range(0, len(val), BATCH):
            chosen = [(c, b, prefix(c, b, k)) for c, b in val[i:i + BATCH]]
            made = shaped(model, inputs(chosen, targets), steps).clamp(-1, 1)
            wanted = targets.fields([(c, b) for c, b, _ in chosen])
            inside, truly = made < 0, wanted < 0
            ious += ((inside & truly).sum((1, 2, 3)) / (inside | truly).sum((1, 2, 3)).clamp(min=1)).tolist()
            errors.append((made - wanted).abs().mean().item())
        result[k] = (float(np.mean(ious)), float(np.mean(errors)))
    return result


def first_sight_box(clip, b):
    t = clip.first_seen(b)
    points = seen_points(clip, b, [t])
    to_cam = clip.in_cam[b, t]
    in_cam = points @ to_cam[:3, :3].T + to_cam[:3, 3]
    low, high = np.percentile(in_cam, 5, axis=0), np.percentile(in_cam, 95, axis=0)
    side = BOX_MARGIN * float((high - low).max())
    back = np.linalg.inv(to_cam)
    rotation = back[:3, :3]
    centre_body = back[:3, :3] @ ((low + high) / 2) + back[:3, 3]
    turn, size = clip.turns[b], clip.scales[b]
    return {"center": centre_body @ turn / size, "rotation": turn.T @ rotation, "scale": size / side}


def made_boxes(args):
    clips = val_clips(args.data) + [Clip(n, args.data) for n in movi_clips()]
    rows = [(f"{c.name}_{b}", c.assets[b], first_sight_box(c, b)) for c, b in objects(clips, {p.stem for p in COLOURED.glob("*.npz")}, "true")]
    np.savez(BOXES, name=[r[0] for r in rows], asset=[r[1] for r in rows], center=np.stack([r[2]["center"] for r in rows]),
             rotation=np.stack([r[2]["rotation"] for r in rows]), scale=np.array([r[2]["scale"] for r in rows]))
    print(len(rows), "boxes in", BOXES, flush=True)


def val_clips(data):
    return [Clip(Path(c).name, data) for c in split(data, "val") if (KUBRIC_VAL / f"{Path(c).name}.meshes.npz").exists()]


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    held_out = val_clips(args.data)
    train_clips = [Clip(n, args.data) for n in (args.train or movi_clips())]
    have = made_keys(args.boxes)
    taught = objects(train_clips, have, args.boxes, set() if args.train else {a for c in held_out for a in c.assets})
    assets = sorted({c.assets[b] for c, b in taught})
    kept = set(np.random.default_rng(2).permutation(assets)[:round(len(assets) * args.share)])
    taught = [(c, b) for c, b in taught if c.assets[b] in kept]
    val = taught if args.train else objects(held_out, have, args.boxes)
    taught += rendered(args.rendered, {a for c in held_out for a in c.assets})
    targets = Targets(args.boxes, taught + val)
    model = Build(flow=args.flow, filled=args.filled).cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=False)["model"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    print(f"{len(taught)} train objects ({len(train_clips)} clips), {len(val)} val objects, {sum(x.numel() for x in model.parameters()) / 1e6:.1f}M weights", flush=True)
    some_taught = [taught[i] for i in sorted(np.random.default_rng(1).choice(len(taught), min(len(taught), FITTED), replace=False))]
    rng, seen, began, best = np.random.default_rng(0), [], time.time(), -1.0
    pool = ThreadPoolExecutor(8)
    upcoming = drawn(taught, BATCH, rng)
    for step in range(1, args.steps + 1):
        chosen, upcoming = upcoming, drawn(taught, BATCH, rng)
        read_ahead(pool, upcoming)
        each = losses(model, chosen, targets)[0]
        optimiser.zero_grad()
        each.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        seen.append(each.item())
        if step % args.every == 0:
            model.eval()
            result = checked(model, val, targets, args.val_frames)
            fitted = checked(model, some_taught, targets, args.val_frames[-1:])[args.val_frames[-1]][0]
            model.train()
            print(f"step {step} ({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB) train loss {np.mean(seen):.4f}; val IoU / field error by frames seen: "
                  + ", ".join(f"{k}: {iou:.3f} / {loss:.3f}" for k, (iou, loss) in result.items()) + f"; train IoU at {args.val_frames[-1]} frames {fitted:.3f}", flush=True)
            seen = []
            score_now = result[max(args.val_frames)][0]
            if score_now > best:
                best = score_now
                torch.save({"model": model.state_dict(), "step": step, "boxes": args.boxes, "flow": args.flow, "filled": args.filled}, args.out / "build_best.pt")


@torch.no_grad()
def make(args):
    saved = torch.load(args.weights, weights_only=False)
    model = Build(flow=saved["flow"], filled=saved["filled"]).cuda().eval()
    model.load_state_dict(saved["model"])
    clips = [Clip(n, args.data) for n in args.train] if args.train else val_clips(args.data)
    built = objects(clips, made_keys(saved["boxes"]), saved["boxes"])
    targets = Targets(saved["boxes"], built)
    (args.out / "decoded").mkdir(parents=True, exist_ok=True)
    for c, b in built:
        frames = prefix(c, b, args.frames)
        field = shaped(model, inputs([(c, b, frames)], targets), args.sample_steps)[0].clamp(-1, 1).cpu().numpy()
        box = targets.box(c, b)
        np.savez(args.out / "decoded" / f"{c.name}_{b}.npz", **skinned((1 - field + args.grow / TRUNCATION) / 2, *depth_field(c, b, frames, box, FINE), box))
        print(c.name, b, c.assets[b], "closed surface,", len(frames), "frames", flush=True)


def depth_field(clip, b, frames, box, n):
    centre, rotation, scale = box
    tau = TRUNCATION * clip.scales[b] / scale / n
    poses = torch.from_numpy(clip.in_cam[b, frames]).float().cuda()
    K = torch.from_numpy(clip.K[frames]).float().cuda()
    depth = torch.from_numpy(np.asarray(clip.depth[frames], np.float32)).cuda()
    labels = torch.from_numpy(clip.inner[frames]).cuda()
    colour = torch.from_numpy(np.asarray(clip.rgb[frames])).cuda()
    H, W = depth.shape[1:]
    seen = torch.arange(len(frames), device="cuda")[:, None]
    signed, painted = torch.zeros(n ** 3, device="cuda"), torch.zeros(n ** 3, 3, device="cuda")
    index = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for chunk in torch.split(torch.arange(n ** 3), 2 ** 18):
        where = ((index[chunk].double() + 0.5) / n - 0.5) / scale @ torch.from_numpy(rotation).T + torch.from_numpy(centre)
        local = (where * clip.scales[b] @ torch.from_numpy(clip.turns[b]).T).float().cuda()
        cam = (poses[:, :3, :3] @ local.T + poses[:, :3, 3:]).transpose(1, 2)
        z = cam[..., 2]
        u = K[:, None, 0, 0] * cam[..., 0] / z + K[:, None, 0, 2]
        v = K[:, None, 1, 1] * cam[..., 1] / z + K[:, None, 1, 2]
        inside = (z > 0) & (u >= 0.5) & (u < W - 0.5) & (v >= 0.5) & (v < H - 0.5)
        ui, vi = u.long().clamp(0, W - 1), v.long().clamp(0, H - 1)
        smooth, flat = between_pixels(depth, seen, u, v)
        band = torch.maximum(torch.full_like(z, tau), 2 * z / K[:, None, 0, 0])
        d = torch.where(flat < band / 2, smooth, depth[seen, vi, ui])
        gap = d - z
        mine = labels[seen, vi * labels.shape[1] // H, ui * labels.shape[2] // W] == b + 1
        valid = inside & (d > 0) & ((gap > band) | (mine & (gap > -band)))
        near = valid & mine & (gap.abs() < band)
        weight = valid.sum(0)
        signed[chunk.cuda()] = torch.where(weight > 0, ((gap / band).clamp(-1, 1) * valid).sum(0) / weight.clamp(min=1), -2.0)
        painted[chunk.cuda()] = torch.where(near.any(0)[:, None], (colour[seen, vi, ui].float() / 255 * near[..., None]).sum(0) / near.sum(0).clamp(min=1)[:, None], -1.0)
    return signed.reshape(n, n, n).cpu().numpy(), painted.reshape(n, n, n, 3).cpu().numpy()


def between_pixels(depth, seen, u, v):
    H, W = depth.shape[1:]
    u0, v0 = (u - 0.5).floor().long().clamp(0, W - 2), (v - 0.5).floor().long().clamp(0, H - 2)
    a, c = (u - 0.5 - u0).clamp(0, 1), (v - 0.5 - v0).clamp(0, 1)
    corners = torch.stack([depth[seen, v0, u0], depth[seen, v0, u0 + 1], depth[seen, v0 + 1, u0], depth[seen, v0 + 1, u0 + 1]])
    smooth = (1 - c) * ((1 - a) * corners[0] + a * corners[1]) + c * ((1 - a) * corners[2] + a * corners[3])
    return smooth, corners.amax(0) - corners.amin(0)


def skinned(filled, signed, painted, box):
    centre, rotation, scale = box
    n = len(signed)
    guessed = zoom(filled, n / len(filled), order=1)
    seen = signed > -1.5
    field = np.where(seen, (1 - signed) / 2, guessed)
    pieces, _ = label(field > 0.5)
    sizes = np.bincount(pieces.ravel())
    big = np.flatnonzero(sizes >= sizes[1:].max() / 10)
    field = np.where(binary_dilation(np.isin(pieces, big[big > 0]), iterations=2), field, 0)
    vertices, faces, _, _ = marching_cubes(np.pad(field, 1), 0.5)
    cell = tuple(np.clip(np.rint(vertices - 1), 0, n - 1).astype(int).T)
    apart, nearest = distance_transform_edt(painted[..., 0] < 0, return_indices=True)
    colours = np.where((apart[cell] <= TRUNCATION)[:, None], painted[tuple(nearest[:, *cell])] * 255, 128).astype(np.uint8)
    vertices = (((vertices - 0.5) / n - 0.5) / scale) @ rotation.T + centre
    return dict(vertices=vertices, faces=faces, normals=trimesh.Trimesh(vertices, faces, process=False).vertex_normals,
                colours=colours, diameter=pdist(vertices[ConvexHull(vertices).vertices]).max())


def seen_points(clip, b, frames, inner=False):
    points = []
    for t in frames:
        depth = np.asarray(clip.depth[t], np.float64)
        H, W = depth.shape
        mine = (clip.inner if inner else clip.labels)[t] == b + 1
        v, u = np.nonzero(mine[np.arange(H)[:, None] * mine.shape[0] // H, np.arange(W)[None] * mine.shape[1] // W] & (depth > 0))
        z = depth[v, u]
        K = clip.K[t]
        cam = np.stack([(u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
        points.append((np.linalg.inv(clip.in_cam[b, t]) @ cam.T).T[:, :3])
    return np.concatenate(points)


def placed(mesh, clip, b):
    return mesh["vertices"] * clip.scales[b] @ clip.turns[b].T, mesh["faces"]


def look_of(clip, b, frames):
    v = look(clip, b, frames).numpy()
    return v / max(np.linalg.norm(v), 1e-9)


def boxed(vertices):
    low, high = vertices.min(0), vertices.max(0)
    return (vertices - (low + high) / 2) * 0.99999 / (high - low).max()


def retrieved(asset, box):
    mesh = np.load(COLOURED / f"{asset}.npz")
    centre, rotation, scale = box
    return {"vertices": (boxed(mesh["vertices"]) / scale) @ rotation.T + centre, "faces": mesh["faces"]}


def scoring_clips(data):
    global SCORED
    SCORED = {c.name: c for c in val_clips(data)}


def scored_one(job):
    clip_name, b, frames, decoded, nearest_asset = job
    c = SCORED[clip_name]
    seen = seen_points(c, b, frames, inner=True)
    if len(seen) < MIN_SEEN:
        return None
    true_mesh = np.load(COLOURED / f"{c.assets[b]}.npz")
    size = float(true_mesh["diameter"]) * c.scales[b]
    true = surface(*placed(true_mesh, c, b))
    made = score(surface(*placed(np.load(decoded), c, b)), true, seen, size)
    if nearest_asset is None:
        return (made,)
    tight = cube(CUBES / f"{c.assets[b]}.npz")["box"]
    return made, score(surface(*hull(seen)), true, seen, size), score(surface(*placed(retrieved(nearest_asset, tight), c, b)), true, seen, size)


def scored(args):
    clips = val_clips(args.data)
    val_assets = {a for c in clips for a in c.assets}
    if args.baselines:
        taught = [(c, b) for c in (Clip(n, args.data) for n in movi_clips()) for b in range(len(c.assets)) if c.assets[b] not in val_assets and c.first_seen(b) is not None]
        library = np.stack([look_of(c, b, prefix(c, b, len(c.labels))) for c, b in taught])
    jobs = []
    for c, b in objects(clips, made_keys("true"), "true"):
        decoded = args.out / "decoded" / f"{c.name}_{b}.npz"
        if decoded.exists():
            frames = prefix(c, b, args.frames)
            nearest = taught[int(np.argmax(library @ look_of(c, b, frames)))] if args.baselines else None
            jobs.append((c.name, b, frames, decoded, nearest and nearest[0].assets[nearest[1]]))
    with ProcessPoolExecutor(args.workers, get_context("spawn"), scoring_clips, (args.data,)) as pool:
        rows = list(pool.map(scored_one, jobs))
    print(sum(r is None for r in rows), "bodies left out: under", MIN_SEEN, "seen points once the masks shrink by one label cell", flush=True)
    jobs, rows = zip(*[(job, row) for job, row in zip(jobs, rows) if row is not None])
    names = ("made", "hull", "nearest train object by Pi4 look")[:len(rows[0])]
    for job, row in zip(jobs, rows):
        print(f"{job[0]}_{job[1]}", " ".join(f"{name.split()[0]} {r.unseen_chamfer_share:.3f}/{r.chamfer_share:.3f}" for name, r in zip(names, row)), "(never-seen side / all chamfer, share of size)", flush=True)
    for i, name in enumerate(names):
        print(f"{name}: {len(rows)} bodies, {args.frames} frames: never-seen chamfer {np.nanmean([r[i].unseen_chamfer_share for r in rows]):.3f} (median {np.nanmedian([r[i].unseen_chamfer_share for r in rows]):.3f}), "
              f"covered {np.nanmean([r[i].unseen_covered for r in rows]):.2f}, seen-side chamfer {np.mean([r[i].seen_chamfer_share for r in rows]):.4f} (median {np.median([r[i].seen_chamfer_share for r in rows]):.4f}), chamfer {np.mean([r[i].chamfer_share for r in rows]):.3f}, IoU {np.mean([r[i].iou for r in rows]):.3f}", flush=True)
    shapes = args.out / "shapes"
    for c in clips:
        (shapes / c.name).mkdir(parents=True, exist_ok=True)
        for b in reversed(range(len(c.assets))):
            link, made = shapes / c.name / f"{c.assets[b]}.npz", args.out / "decoded" / f"{c.name}_{b}.npz"
            link.unlink(missing_ok=True)
            link.symlink_to(made if made.exists() else COLOURED / f"{c.assets[b]}.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "make", "score", "boxes"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", nargs="+", help="default: every MOVi clip")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weights", type=Path)
    p.add_argument("--val-frames", type=int, nargs="+", default=list(VAL_PREFIXES), help="train: val IoU after this many frames seen; the best checkpoint is picked on the most")
    p.add_argument("--baselines", action="store_true", help="score: also the hull of the seen points and the nearest train object")
    p.add_argument("--share", type=float, default=1.0, help="train: the share of the train objects (by asset) to train on")
    p.add_argument("--grow", type=float, default=0.0, help="make: the guessed surface drawn this many cells further out")
    p.add_argument("--sample-steps", type=int, default=STEPS, help="make: the denoiser's steps")
    p.add_argument("--rendered", type=int, default=0, help="train: also this many objects rendered from meshes (GSO and Objaverse-LVIS, build_objects), the Kubric val assets left out")
    p.add_argument("--flow", action="store_true", help="train: build as a denoiser of the field (flow matching) in place of a regression")
    p.add_argument("--filled", action="store_true", help="train: build regresses filled or empty per cell (weighted cross-entropy), as the build before the distance field")
    p.add_argument("--init", type=Path, help="train: start from these weights; new parts start at zero")
    p.add_argument("--workers", type=int, default=SCORE_WORKERS, help="score: processes, about 2.6 GB of memory each")
    p.add_argument("--frames", type=int, default=24, help="make and score: the first frames each object is seen in")
    p.add_argument("--boxes", choices=tuple(FOLDERS), default="first_sight", help="train: each cube's box, the asset's true tight box (a stand-in) or set from the points seen at first sight")
    args = p.parse_args()
    {"train": train, "make": make, "score": scored, "boxes": made_boxes}[args.mode](args)


if __name__ == "__main__":
    main()
