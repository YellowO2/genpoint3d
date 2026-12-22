# the ground every shape is made and scored on: a clip with its true masks and poses, an object's true box, its seen side from depth, and the shape score
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.ndimage import binary_dilation, distance_transform_edt, label, zoom
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes

from genpoint3d.data.clips import load
from genpoint3d.evaluate.shape.score import score, surface
from genpoint3d.model.fourd.data import COLOURED, KUBRIC_VAL, MOVI, SCRATCH, copied_from

CUBES = SCRATCH / "cache" / "gso_cubes"
TRUNCATION = 3.0
MIN_CELLS = 8
MIN_SEEN = 4
FINE = 256
SCORE_WORKERS = 8


class Clip:
    def __init__(self, name, data):
        self.name = name
        if name.startswith("f"):
            camera = np.load(MOVI / f"{name}.camera.npz")
            self.rgb, self.depth = np.load(MOVI / f"{name}.npy", mmap_mode="r"), np.load(MOVI / f"{name}.depth384.npy", mmap_mode="r")
            H, W = self.full = camera["hw"]
            self.K = camera["intrinsics"] * np.array([[self.rgb.shape[2] / W], [self.rgb.shape[1] / H], [1.0]])
            self.in_cam = camera["extrinsics"][None].astype(np.float64) @ np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
            folder = MOVI
        else:
            clip, _ = load(Path(data) / "kubric" / name, "true", "tracking")
            self.rgb, self.depth = clip.frames, clip.depth
            self.full = clip.depth.shape[1:]
            self.K = np.repeat(clip.intrinsics[None], len(clip.frames), 0)
            self.in_cam = clip.world_to_cam[None] @ np.linalg.inv(clip.world_to_cam[0]) @ np.load(KUBRIC_VAL / f"{name}.poses.npy").astype(np.float64)
            folder = KUBRIC_VAL
        self.labels = np.load(folder / f"{name}.labels.npy")
        self.folder = folder
        meshes = np.load(folder / f"{name}.meshes.npz")
        self.assets, self.scales, self.turns = [str(a) for a in meshes["asset"]], meshes["scale"].astype(np.float64), meshes["turn"].astype(np.float64)

    def pixel_centres(self, size):
        return [copied_from(size, full) * shown / full for shown, full in zip(self.depth.shape[2:0:-1], self.full[::-1])]

    @cached_property
    def cells(self):
        return np.stack([(self.labels == b + 1).sum((1, 2)) for b in range(len(self.assets))])

    @cached_property
    def inner(self):
        return inner_labels(np.load(self.folder / f"{self.name}.labels384.npy"))

    def first_seen(self, b):
        shown = np.flatnonzero(self.cells[b] >= MIN_CELLS)
        return int(shown[0]) if len(shown) else None


def inner_labels(labels):
    padded = np.pad(labels, ((0, 0), (1, 1), (1, 1)), mode="edge")
    same = (padded[:, :-2, 1:-1] == labels) & (padded[:, 2:, 1:-1] == labels) & (padded[:, 1:-1, :-2] == labels) & (padded[:, 1:-1, 2:] == labels)
    return np.where(same, labels, 0)


def objects(clips):
    return [(c, b) for c in clips for b in range(len(c.assets)) if (CUBES / f"{c.assets[b]}.npz").exists() and c.first_seen(b) is not None]


def cube_box(path):
    saved = np.load(path)
    return saved["center"], saved["rotation"], float(saved["scale"])


def true_box(clip, b):
    return cube_box(CUBES / f"{clip.assets[b]}.npz")


def prefix(clip, b, k):
    first = clip.first_seen(b)
    return list(range(first, min(first + k, len(clip.labels))))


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
        u, v = [torch.from_numpy(np.interp(at.cpu().numpy(), centres, np.arange(len(centres)) + 0.5)).to(at) for at, centres in ((u, clip.pixel_centres(W)[0]), (v, clip.pixel_centres(H)[1]))]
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
        cam = np.stack([(clip.pixel_centres(W)[0][u] - K[0, 2]) * z / K[0, 0], (clip.pixel_centres(H)[1][v] - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
        points.append((np.linalg.inv(clip.in_cam[b, t]) @ cam.T).T[:, :3])
    return np.concatenate(points)


def turned(mesh, scale, turn):
    return mesh["vertices"] * scale @ turn.T, mesh["faces"]


def placed(mesh, clip, b):
    return turned(mesh, clip.scales[b], clip.turns[b])


def scored_one(job):
    seen, asset, scale, turn, decoded = job
    if len(seen) < MIN_SEEN:
        return None
    true_mesh = np.load(COLOURED / f"{asset}.npz")
    size = float(true_mesh["diameter"]) * scale
    true = surface(*turned(true_mesh, scale, turn))
    return score(surface(*turned(np.load(decoded), scale, turn)), true, seen, size)


def scored(args):
    clips = [Clip(n, args.data) for n in sorted({p.stem.rsplit("_", 1)[0] for p in (args.out / "decoded").glob("*.npz")})]
    jobs = []
    for c, b in objects(clips):
        decoded = args.out / "decoded" / f"{c.name}_{b}.npz"
        if decoded.exists():
            jobs.append((seen_points(c, b, prefix(c, b, args.frames), inner=True), c.assets[b], c.scales[b], c.turns[b], decoded))
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        rows = list(pool.map(scored_one, jobs))
    print(sum(r is None for r in rows), "bodies left out: under", MIN_SEEN, "seen points once the masks shrink by one label cell", flush=True)
    named = [(job[4].stem, row) for job, row in zip(jobs, rows) if row is not None]
    for name, r in named:
        print(name, f"made {r.unseen_chamfer_share:.3f}/{r.chamfer_share:.3f} (never-seen side / all chamfer, share of size)", flush=True)
    of = lambda field: [getattr(r, field) for _, r in named]
    print(f"made: {len(named)} bodies, {args.frames} frames: never-seen chamfer {np.nanmean(of('unseen_chamfer_share')):.3f} (median {np.nanmedian(of('unseen_chamfer_share')):.3f}), "
          f"covered {np.nanmean(of('unseen_covered')):.2f}, seen-side chamfer {np.mean(of('seen_chamfer_share')):.4f} (median {np.median(of('seen_chamfer_share')):.4f}), chamfer {np.mean(of('chamfer_share')):.3f}, IoU {np.mean(of('iou')):.3f}", flush=True)
    shapes = args.out / "shapes"
    for c in clips:
        (shapes / c.name).mkdir(parents=True, exist_ok=True)
        for b in reversed(range(len(c.assets))):
            link, made = shapes / c.name / f"{c.assets[b]}.npz", args.out / "decoded" / f"{c.name}_{b}.npz"
            link.unlink(missing_ok=True)
            link.symlink_to(made if made.exists() else COLOURED / f"{c.assets[b]}.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True, help="a folder with decoded/<clip>_<body>.npz")
    p.add_argument("--workers", type=int, default=SCORE_WORKERS)
    p.add_argument("--frames", type=int, default=24, help="the first frames each object is seen in")
    scored(p.parse_args())


if __name__ == "__main__":
    main()
