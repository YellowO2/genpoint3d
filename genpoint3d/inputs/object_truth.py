"""Training data: each cached Kubric clip's true object surfaces, poses and per-cell object labels, from its MOVi-F twin."""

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

SURFACE, LABELS, POSES = ".surface.npy", ".labels.npy", ".poses.npy"
SURFACE_POINTS = 2048
PIXEL_SHIFTS, FRAME_SHIFTS = (-0.5, 0.0, 0.5), (-1, 0, 1)
PIXEL_SHIFT = 0.0
CENTRE_M, OFF_MESH_M = 0.001, 0.001


@lru_cache(maxsize=64)
def true_mesh(asset, size, gso):
    corners, walls = shape(asset, Path(gso), size, FINE)
    return trimesh.Trimesh(corners, np.array(walls), process=False)


def mesh_distance(mesh, points):
    return np.concatenate([mesh_distance_chunk(mesh, chunk) for chunk in np.array_split(points, -(-len(points) // 256))])


def mesh_distance_chunk(mesh, points):
    centres = mesh.triangles_center
    reach = np.linalg.norm(mesh.triangles - centres[:, None], axis=2).max(1)
    tree = cKDTree(centres)
    nearest = tree.query(points, k=1)[1]
    bound = np.linalg.norm(trimesh.triangles.closest_point(mesh.triangles[nearest], points) - points, axis=1)
    near = tree.query_ball_point(points, bound + reach.max())
    point = np.repeat(np.arange(len(points)), [len(n) for n in near])
    triangle = np.concatenate(near).astype(int)
    keep = np.linalg.norm(points[point] - centres[triangle], axis=1) - reach[triangle] <= bound[point]
    point, triangle = point[keep], triangle[keep]
    gap = np.linalg.norm(trimesh.triangles.closest_point(mesh.triangles[triangle], points[point]) - points[point], axis=1)
    distance = np.full(len(points), np.inf)
    np.minimum.at(distance, point, gap)
    return distance


def movi_index(fraction, side, shift):
    return np.clip(np.floor(fraction * side + shift).astype(int), 0, side - 1)


def surfaces(name, saved, twin, turn, place, gso):
    segment, traj0, centre0 = saved["segment"].numpy(), saved["traj_metric"][0].double().numpy(), saved["centre_metric"][0].double().numpy()
    K = len(twin["asset"])
    if segment.max() > K:
        raise ValueError(f"{name}: segment id {segment.max()} but the twin has {K} objects")
    surface, on_mesh = np.zeros((K, SURFACE_POINTS, 3), np.float32), {}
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
            on_mesh[k] = mesh_distance(mesh, (traj0[own] - centre) @ rotation)
    return surface, on_mesh


def object_poses(name, saved, turn, place):
    segment, traj, centre = saved["segment"].numpy(), saved["traj_metric"].double().numpy(), saved["centre_metric"].double().numpy()
    pose = np.zeros(turn.shape[:2] + (4, 4))
    pose[..., :3, :3] = turn @ turn[:, :1].transpose(0, 1, 3, 2)
    pose[..., :3, 3] = place
    pose[..., 3, 3] = 1
    landing = {}
    for k in np.unique(segment[segment > 0]):
        own = np.flatnonzero(segment == k)
        off = np.linalg.norm(centre[:, own[0]] - place[k - 1], axis=1).max()
        if off > CENTRE_M:
            raise ValueError(f"{name}: object {k}'s pose sits {off * 1000:.2f} mm from its cached centre at some frame")
        moved = np.einsum("tij,nj->tni", pose[k - 1, :, :3, :3], traj[0, own] - place[k - 1, 0]) + place[k - 1, :, None]
        landing[int(k)] = np.linalg.norm(moved - traj[:, own], axis=2).ravel()
    return pose.astype(np.float32), landing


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
    turn, place = poses(twin)
    surface, on_mesh = surfaces(name, saved, twin, turn, place, gso)
    pose, landing = object_poses(name, saved, turn, place)
    label = labels(twin, (cnn[0], cnn[2], cnn[3]))
    agree, seen = alignment(saved, twin)
    worst = max((float(np.median(d)) for d in on_mesh.values()), default=0.0)
    if worst > OFF_MESH_M:
        return {"name": name, "failed": f"an object's tracked points sit {worst * 1000:.1f} mm (median) off its mesh", "on_mesh": on_mesh, "landing": landing}
    worst = max((float(np.median(d)) for d in landing.values()), default=0.0)
    if worst > OFF_MESH_M:
        return {"name": name, "failed": f"an object's frame-0 points moved by its pose land {worst * 1000:.1f} mm (median) off its tracks", "on_mesh": on_mesh, "landing": landing}
    for suffix, array in ((SURFACE, surface), (LABELS, label), (POSES, pose)):
        unfinished = frames_dir / f".{name}{suffix}"
        np.save(unfinished, array)
        unfinished.rename(frames_dir / f"{name}{suffix}")
    return {"name": name, "on_mesh": on_mesh, "landing": landing, "agree": agree, "seen": seen, "shapes": (surface.shape, label.shape, pose.shape)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", type=Path, default=Path.home() / "scratch" / "movi_objects")
    p.add_argument("--gso", default=str(Path.home() / "scratch" / "gso"))
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    jobs = [(c.stem, cache, frames_dir, args.objects, args.gso) for cache, frames_dir in CACHES.items() for c in sorted(cache.glob("*.pt"))
            if (args.objects / f"{c.stem}.npz").exists() and not all((frames_dir / f"{c.stem}{s}").exists() for s in (SURFACE, LABELS, POSES))]
    print(f"{len(jobs)} clips with a twin to do", flush=True)
    jobs = jobs[: args.limit]
    object_medians, clip_medians, points, landing_medians, landing_max, landing_over, landing_count, agree, seen, failed, skipped = [], [], [], [], [], 0, 0, 0, 0, [], []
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
                    print(f"  {r['name']}: surface {r['shapes'][0]} float32 m, labels {r['shapes'][1]} uint8, poses {r['shapes'][2]} float32 m", flush=True)
            object_medians += [float(np.median(d)) for d in r["on_mesh"].values()]
            clip_medians.append(float(np.median(np.concatenate(list(r["on_mesh"].values())))) if r["on_mesh"] else 0.0)
            points.append(np.concatenate(list(r["on_mesh"].values())) if r["on_mesh"] else np.zeros(0))
            landing_medians += [float(np.median(d)) for d in r["landing"].values()]
            landing_max += [float(d.max()) for d in r["landing"].values()]
            landing_over += sum(int((d > 0.001).sum()) for d in r["landing"].values())
            landing_count += sum(len(d) for d in r["landing"].values())
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    om, cm, pt = np.array(object_medians) * 1000, np.array(clip_medians) * 1000, np.concatenate(points) * 1000
    print(f"{len(clip_medians)} clips checked, {len(failed)} failed, {len(skipped)} with no segment left out")
    print(f"tracked point to its placed mesh, mm. Per clip median: median {np.median(cm):.2f}, 99% {np.percentile(cm, 99):.2f}, max {cm.max():.2f}")
    print(f"  per object median: median {np.median(om):.2f}, 99% {np.percentile(om, 99):.2f}, max {om.max():.2f} ({len(om)} objects)")
    print(f"  all points: median {np.median(pt):.2f}, 90% {np.percentile(pt, 90):.2f}, 99% {np.percentile(pt, 99):.2f}, over 1 cm {(pt > 10).mean():.3%}")
    lm, lx = np.array(landing_medians) * 1000, np.array(landing_max) * 1000
    print(f"frame-0 tracked points moved by the pose, to their track at every frame, mm. Per object median: median {np.median(lm):.3f}, 99% {np.percentile(lm, 99):.3f}, max {lm.max():.3f}; per object max: median {np.median(lx):.3f}, 99% {np.percentile(lx, 99):.3f}, max {lx.max():.3f}; point-frames over 1 mm {landing_over / landing_count:.4%} of {landing_count}")
    print(f"seen points whose MOVi pixel shows their segment, of {seen}: rows frame shift {FRAME_SHIFTS}, columns pixel shift {PIXEL_SHIFTS}")
    print(np.array2string(agree / max(seen, 1), precision=4))
    if failed:
        raise SystemExit(f"{len(failed)} clips failed the mesh check: {' '.join(sorted(failed)[:20])}")


if __name__ == "__main__":
    main()
