import argparse
import os

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

SIZE, FOV_DEG = 512, 60.0
FOCAL = SIZE / 2 / np.tan(np.radians(FOV_DEG / 2))
K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.0]])
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
EDGE_ITERATIONS = 2
MIN_MASK_PX = 20
POSE_SHIFT_M, POSE_TURN_DEG = 0.003, 1.5
DEPTH_SCALE, DEPTH_SHIFT_M = 0.01, 0.005
SURFACE_SAMPLES = 100000
FIT_PIXELS = 30
TRACKED_POINTS = 7
FUSED_GRID_M = 0.001
ROOM_CLIPS = os.path.expanduser("~/data/true_world/room_clips")
GSO = os.path.expanduser("~/data/gso")
OUT = os.path.expanduser("~/data/shape_input_fixer")


def masks_of(seg_t, k):
    inside = (seg_t == k).astype(np.uint8)
    edge = cv2.morphologyEx(inside, cv2.MORPH_GRADIENT, KERNEL, iterations=EDGE_ITERATIONS)
    return inside.astype(bool), inside.astype(bool) & ~edge.astype(bool)


def backproject(depth, mask):
    v, u = np.nonzero(mask)
    d = depth[v, u].astype(np.float64)
    return np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1), v, u


def z_depth(ray_distance):
    v, u = np.mgrid[:SIZE, :SIZE]
    norm = np.sqrt(1 + ((u + 0.5 - K[0, 2]) / K[0, 0]) ** 2 + ((v + 0.5 - K[1, 2]) / K[1, 1]) ** 2)
    return (ray_distance / norm).astype(np.float32)


def jitter(rng, n, centre):
    out = np.tile(np.eye(4), (n, 1, 1))
    R = Rotation.from_rotvec(rng.normal(size=(n, 3)) * np.radians(POSE_TURN_DEG) / np.sqrt(3)).as_matrix()
    out[:, :3, :3] = R
    out[:, :3, 3] = centre - R @ centre + rng.normal(size=(n, 3)) * POSE_SHIFT_M / np.sqrt(3)
    return out


def body_cloud(frames, seg, depth, k, c2w, poses_est, mult, add):
    pts, mark = [], []
    for f in frames:
        inside, interior = masks_of(seg[f], k)
        p, v, u = backproject(depth[f] * mult[f] + add[f], inside)
        world = p @ c2w[f][:3, :3].T + c2w[f][:3, 3]
        inv = np.linalg.inv(poses_est[f])
        pts.append(world @ inv[:3, :3].T + inv[:3, 3])
        mark.append(np.where(interior[v, u], 1.0, 0.5))
    return np.concatenate(pts), np.concatenate(mark)


def fitted_depth(frames, seg, depth, k, c2w, w2c, poses, poses_jit, mult, add, rng):
    mult, add = mult.copy(), add.copy()
    for f in frames:
        v, u = np.nonzero(masks_of(seg[f], k)[0])
        pick = rng.choice(len(v), min(FIT_PIXELS, len(v)), replace=False)
        v, u = v[pick], u[pick]
        d_true = depth[f][v, u].astype(np.float64)
        cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d_true, (v + 0.5 - K[1, 2]) / K[1, 1] * d_true, d_true, np.ones(len(v))], -1)
        target = (cam @ (w2c[f] @ poses_jit[f] @ np.linalg.inv(poses[f]) @ c2w[f]).T)[:, 2]
        d_noisy = d_true * mult[f] + add[f]
        a, c = np.linalg.lstsq(np.stack([d_noisy, np.ones(len(v))], -1), target, rcond=None)[0]
        mult[f], add[f] = mult[f] * a, add[f] * a + c
    return mult, add


def farthest_points(points, n, rng):
    chosen = [rng.integers(len(points))]
    gap = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(n - 1):
        chosen.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.array(chosen)


def fixer_input(clip, render, depth, frames_dir, i, name):
    rng = np.random.default_rng(i)
    k = i + 1
    mesh = trimesh.load(os.path.join(GSO, name, "visual_geometry.obj"), force="mesh", skip_materials=True)
    rot, eye = clip["rot"], clip["eye"]
    w2c = np.tile(np.eye(4), (len(rot), 1, 1))
    w2c[:, :3, :3] = rot
    w2c[:, :3, 3] = -np.einsum("tij,tj->ti", rot, eye)
    c2w = np.linalg.inv(w2c)
    poses = clip["poses"][:, i]
    seg = render["seg"]
    frames = np.array([t for t in range(len(seg)) if (seg[t] == k).sum() >= MIN_MASK_PX])
    interior_count = {t: masks_of(seg[t], k)[1].sum() for t in frames}
    best = max(interior_count, key=interior_count.get)
    n = len(poses)
    noisy_s, noisy_b = rng.normal(0, DEPTH_SCALE, n), rng.normal(0, DEPTH_SHIFT_M, n)
    poses_jit = poses @ jitter(rng, n, mesh.bounds.mean(0))
    e_mult, e_add = fitted_depth(frames, seg, depth, k, c2w, w2c, poses, poses_jit, 1 + noisy_s, noisy_b, rng)
    inside, interior = masks_of(seg[best], k)
    true_cam, v, u = backproject(depth[best], inside)
    marks = np.where(interior[v, u], 1.0, 0.5)
    inner = np.nonzero(marks > 0.8)[0]
    tracked = inner[farthest_points(true_cam[inner], TRACKED_POINTS, rng)]
    noisy_cam = backproject(depth[best] * (1 + noisy_s[best]) + noisy_b[best], inside)[0]
    pts, _ = body_cloud(frames, seg, depth, k, c2w, poses_jit, e_mult, e_add)
    fused_cam = (pts @ poses_jit[best][:3, :3].T + poses_jit[best][:3, 3]) @ w2c[best][:3, :3].T + w2c[best][:3, 3]
    fused_cam = np.unique(np.round(fused_cam / FUSED_GRID_M), axis=0) * FUSED_GRID_M
    surface = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES, seed=0)[0]
    surface_cam = (surface @ poses[best][:3, :3].T + poses[best][:3, 3]) @ w2c[best][:3, :3].T + w2c[best][:3, 3]
    return {"rgb": np.array(Image.open(os.path.join(frames_dir, f"{best:03d}.png")).convert("RGB")), "mask": inside, "depth": depth[best].astype(np.float32), "K": K,
            "true_cam": true_cam, "marks": marks, "tracked_points": true_cam[tracked], "single_true_points": true_cam, "single_noisy_points": noisy_cam,
            "fused_points": fused_cam, "fused_marks": np.ones(len(fused_cam)), "surface_cam": surface_cam, "true_extent": mesh.extents.max()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="carry_0")
    args = p.parse_args()
    folder = os.path.join(ROOM_CLIPS, args.clip)
    clip, render = np.load(os.path.join(folder, "scene.npz"), allow_pickle=True), np.load(os.path.join(folder, "render.npz"))
    depth = np.stack([z_depth(d) for d in render["depth"]])
    os.makedirs(OUT, exist_ok=True)
    for i, name in enumerate(clip["names"]):
        seen = (render["seg"] == i + 1).sum((1, 2))
        if (seen >= MIN_MASK_PX).sum() < 2:
            print(name, "never seen, skipped")
            continue
        np.savez(os.path.join(OUT, f"{args.clip}__{name[:40]}.npz"), **fixer_input(clip, render, depth, os.path.join(folder, "frames"), i, str(name)))
        print(name, "frames seen", int((seen >= MIN_MASK_PX).sum()), "max px", int(seen.max()), flush=True)


if __name__ == "__main__":
    main()
