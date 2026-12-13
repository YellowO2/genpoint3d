"""Training data: each cached Kubric clip's true object surfaces and per-cell object labels, from its MOVi-F twin."""

import argparse
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from genpoint3d.data.kubric_models import FINE, poses, shape
from genpoint3d.model.tracker.data import CACHES, CNN, STRIDE

SURFACE, LABELS = ".surface.npy", ".labels.npy"
SURFACE_POINTS, CHECK_POINTS = 2048, 200_000
PIXEL_SHIFTS, FRAME_SHIFTS = (-0.5, 0.0, 0.5), (-1, 0, 1)
PIXEL_SHIFT = 0.0
CENTRE_M, OFF_MESH_M = 0.001, 0.002


@lru_cache(maxsize=64)
def true_mesh(asset, size, gso):
    corners, walls = shape(asset, Path(gso), size, FINE)
    return trimesh.Trimesh(corners, np.array(walls), process=False)


def movi_index(fraction, side, shift):
    return np.clip(np.floor(fraction * side + shift).astype(int), 0, side - 1)


def surfaces(name, saved, twin, gso):
    segment, traj0, centre0 = saved["segment"].numpy(), saved["traj_metric"][0].double().numpy(), saved["centre_metric"][0].double().numpy()
    turn, place = poses(twin)
    K = len(twin["asset"])
    if segment.max() > K:
        raise ValueError(f"{name}: segment id {segment.max()} but the twin has {K} objects")
    surface, on_mesh, floor = np.zeros((K, SURFACE_POINTS, 3), np.float32), {}, {}
    for k in range(1, K + 1):
        mesh = true_mesh(str(twin["asset"][k - 1]), float(twin["scale"][k - 1]), gso)
        rotation = turn[k - 1, 0]
        surface[k - 1] = trimesh.sample.sample_surface(mesh, SURFACE_POINTS, seed=int(name) * 100 + k)[0] @ rotation.T
        own = np.flatnonzero(segment == k)
        if len(own):
            centre = centre0[own[0]]
            off = np.linalg.norm(centre - place[k - 1, 0])
            if off > CENTRE_M:
                raise ValueError(f"{name}: object {k}'s cached centre is {off * 100:.2f} cm from the twin's position at frame 0")
            dense = trimesh.sample.sample_surface(mesh, CHECK_POINTS, seed=0)[0] @ rotation.T
            tree = cKDTree(dense)
            on_mesh[k], floor[k] = tree.query(traj0[own] - centre)[0], tree.query(surface[k - 1])[0]
    return surface, on_mesh, floor


def labels(twin, cells):
    T, h, w = cells
    seg = twin["seg"]
    if len(seg) != T:
        raise ValueError(f"twin has {len(seg)} frames, the cache {T}")
    side = seg.shape[1]
    rows = movi_index((STRIDE * np.arange(h) + 0.5) / (STRIDE * h), side, PIXEL_SHIFT)
    cols = movi_index((STRIDE * np.arange(w) + 0.5) / (STRIDE * w), side, PIXEL_SHIFT)
    return seg[:, rows][:, :, cols].astype(np.uint8)


def alignment(saved, twin):
    seg, segment = twin["seg"], saved["segment"].numpy()
    T, side = len(seg), seg.shape[1]
    K, E, (H, W) = saved["intrinsics"].double(), saved["extrinsics"].double(), (int(x) for x in saved["hw"])
    cam = torch.einsum("tij,tnj->tni", E[:, :3, :3], saved["traj_metric"].double()) + E[:, None, :3, 3]
    pix = torch.einsum("tij,tnj->tni", K, cam).numpy()
    u, v = pix[..., 0] / pix[..., 2] / W, pix[..., 1] / pix[..., 2] / H
    seen = saved["visibility"].numpy() & (pix[..., 2] > 0) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    agree = np.zeros((len(FRAME_SHIFTS), len(PIXEL_SHIFTS)), np.int64)
    for a, df in enumerate(FRAME_SHIFTS):
        for b, s in enumerate(PIXEL_SHIFTS):
            for t in range(max(0, -df), min(T, T - df)):
                n = seen[t]
                agree[a, b] += (seg[t + df, movi_index(v[t, n], side, s), movi_index(u[t, n], side, s)] == segment[n]).sum()
    return agree, int(seen.sum())


def clip_truth(job):
    name, cache, frames_dir, objects, gso = job
    torch.set_num_threads(1)
    saved = torch.load(cache / f"{name}.pt", weights_only=False, mmap=True)
    if saved.get("segment") is None:
        return {"name": name, "skipped": "no segment"}
    twin = np.load(objects / f"{name}.npz")
    cnn = np.load(frames_dir / f"{name}{CNN}", mmap_mode="r").shape
    surface, on_mesh, floor = surfaces(name, saved, twin, gso)
    label = labels(twin, (cnn[0], cnn[2], cnn[3]))
    agree, seen = alignment(saved, twin)
    worst = max((float(np.median(on_mesh[k]) - np.median(floor[k])) for k in on_mesh), default=0.0)
    if worst > OFF_MESH_M:
        return {"name": name, "failed": f"an object's tracked points sit {worst * 1000:.1f} mm (median) farther off its mesh than its own samples", "on_mesh": on_mesh, "floor": floor}
    for suffix, array in ((SURFACE, surface), (LABELS, label)):
        unfinished = frames_dir / f".{name}{suffix}"
        np.save(unfinished, array)
        unfinished.rename(frames_dir / f"{name}{suffix}")
    return {"name": name, "on_mesh": on_mesh, "floor": floor, "agree": agree, "seen": seen, "shapes": (surface.shape, label.shape)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", type=Path, default=Path.home() / "scratch" / "movi_objects")
    p.add_argument("--gso", default=str(Path.home() / "scratch" / "gso"))
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    jobs = [(c.stem, cache, frames_dir, args.objects, args.gso) for cache, frames_dir in CACHES.items() for c in sorted(cache.glob("*.pt"))
            if (args.objects / f"{c.stem}.npz").exists() and not all((frames_dir / f"{c.stem}{s}").exists() for s in (SURFACE, LABELS))]
    print(f"{len(jobs)} clips with a twin to do", flush=True)
    jobs = jobs[: args.limit]
    object_medians, floor_medians, clip_medians, points, agree, seen, failed, skipped = [], [], [], [], 0, 0, [], []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(clip_truth, jobs), 1):
            if "skipped" in r:
                skipped.append(r["name"])
                continue
            if "failed" in r:
                failed.append(r["name"])
                print(f"  FAIL {r['name']}: {r['failed']}", flush=True)
            else:
                agree, seen = agree + r["agree"], seen + r["seen"]
                if len(clip_medians) == 0:
                    print(f"  {r['name']}: surface {r['shapes'][0]} float32 m, labels {r['shapes'][1]} uint8", flush=True)
            object_medians += [float(np.median(d)) for d in r["on_mesh"].values()]
            floor_medians += [float(np.median(d)) for d in r["floor"].values()]
            clip_medians.append(float(np.median(np.concatenate(list(r["on_mesh"].values())))) if r["on_mesh"] else 0.0)
            points.append(np.concatenate(list(r["on_mesh"].values())) if r["on_mesh"] else np.zeros(0))
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    om, fm, cm, pt = np.array(object_medians) * 1000, np.array(floor_medians) * 1000, np.array(clip_medians) * 1000, np.concatenate(points) * 1000
    print(f"{len(clip_medians)} clips checked, {len(failed)} failed, {len(skipped)} with no segment left out")
    print(f"tracked point to its placed mesh, mm. Per clip median: median {np.median(cm):.2f}, 99% {np.percentile(cm, 99):.2f}, max {cm.max():.2f}")
    print(f"  per object median: median {np.median(om):.2f}, 99% {np.percentile(om, 99):.2f}, max {om.max():.2f} ({len(om)} objects)")
    print(f"  the same for the mesh's own samples (the floor of this check): median {np.median(fm):.2f}, 99% {np.percentile(fm, 99):.2f}, max {fm.max():.2f}")
    print(f"  per object median minus its floor: median {np.median(om - fm):.2f}, 99% {np.percentile(om - fm, 99):.2f}, max {(om - fm).max():.2f}")
    print(f"  all points: median {np.median(pt):.2f}, 90% {np.percentile(pt, 90):.2f}, 99% {np.percentile(pt, 99):.2f}, over 1 cm {(pt > 10).mean():.3%}")
    print(f"seen points whose MOVi pixel shows their segment, of {seen}: rows frame shift {FRAME_SHIFTS}, columns pixel shift {PIXEL_SHIFTS}")
    print(np.array2string(agree / max(seen, 1), precision=4))
    if failed:
        raise SystemExit(f"{len(failed)} clips failed the mesh check: {' '.join(sorted(failed)[:20])}")


if __name__ == "__main__":
    main()
