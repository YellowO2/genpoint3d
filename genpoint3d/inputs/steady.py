"""Step 1, generate data: render noise averaged out of a clip along its true motion."""
import argparse
from pathlib import Path

import cv2
import numpy as np

REACH, SHADE_CHANGE, DEPTH_GAP, SMOOTH = 4, 0.1, 0.01, 2.0


def unit_rays(shape, fov):
    height, width = shape
    focal = width / 2 / np.tan(np.radians(fov) / 2)
    v, u = np.mgrid[:height, :width] + 0.5
    rays = np.stack([(u - width / 2) / focal, (v - height / 2) / focal, np.ones_like(u)], -1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True), focal


def moved(points, owners, before, after):
    carry = after @ np.linalg.inv(before)
    return np.einsum("hwij,hwj->hwi", carry[owners][..., :3, :3], points) + carry[owners][..., :3, 3]


def steadied(frames, depth, owners, fov, rot, eye, poses, reach=REACH, change=SHADE_CHANGE):
    count, height, width = depth.shape
    rays, focal = unit_rays((height, width), fov)
    poses = np.concatenate([np.tile(np.eye(4), (count, 1, 1, 1)), poses[:count]], 1)
    frames, depth = frames.astype(np.float32), depth.astype(np.float32)
    smooth = np.stack([cv2.GaussianBlur(f, (0, 0), SMOOTH) for f in frames])
    out = []
    for a in range(count):
        world = (rays * depth[a][..., None]) @ rot[a] + eye[a]
        total, weight = np.zeros_like(frames[a]), np.ones((height, width, 1), np.float32)
        for b in range(max(0, a - reach), min(count, a + reach + 1)):
            if b == a:
                continue
            seen = (moved(world, owners[a], poses[a], poses[b]) - eye[b]) @ rot[b].T
            z = np.maximum(seen[..., 2], 1e-6)
            x, y = (focal * seen[..., 0] / z + width / 2 - 0.5).astype(np.float32), (focal * seen[..., 1] / z + height / 2 - 0.5).astype(np.float32)
            far = np.linalg.norm(seen, axis=-1)
            same = (np.abs(cv2.remap(depth[b], x, y, cv2.INTER_LINEAR) - far) < DEPTH_GAP * far) & (x > 1) & (y > 1) & (x < width - 2) & (y < height - 2)
            same &= cv2.remap(owners[b].astype(np.float32), x, y, cv2.INTER_NEAREST) == owners[a]
            shade = np.abs(cv2.remap(smooth[b], x, y, cv2.INTER_LINEAR) - smooth[a]).max(-1) / (smooth[a].max(-1) + 10)
            trust = (same * np.exp(-((shade / change) ** 2)))[..., None].astype(np.float32)
            total += trust * (cv2.remap(frames[b], x, y, cv2.INTER_CUBIC) - frames[a])
            weight += trust
        out.append(np.clip(frames[a] + total / weight, 0, 255).round().astype(np.uint8))
    return np.stack(out)


def steady_clip(folder):
    scene, render = np.load(folder / "scene.npz"), np.load(folder / "render.npz")
    noisy, clean = folder / "frames_noisy", folder / "frames_clean"
    if not noisy.exists():
        clean.rename(noisy)
    clean.mkdir(exist_ok=True)
    frames = np.stack([cv2.imread(str(noisy / f"{t:03d}.png")) for t in range(len(render["depth"]))])
    for t, image in enumerate(steadied(frames, render["depth"], render["seg"], float(scene["fov"]), scene["rot"], scene["eye"], scene["poses"])):
        cv2.imwrite(str(clean / f"{t:03d}.png"), image)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    for folder in p.parse_args().clips:
        steady_clip(folder)
        print(f"{folder.name}: steadied", flush=True)
