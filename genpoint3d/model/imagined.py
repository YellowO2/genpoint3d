"""Step 3 check: each body's imagined mesh from 3D-Fixer at its first sight (true points, sized by true depth), coloured by its first-sight crop, in the body's true frame, for a released tracker in place of the true mesh."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from genpoint3d.model.shape.Body import FEATURE_SIZE, Body
from genpoint3d.model.shape.EmptyCells import RESOLUTION
from genpoint3d.model.shape.FrameEmpty import FrameEmpty
from genpoint3d.model.shape.grid.main import grid
from genpoint3d.model.shape.load_stage import load_stage
from genpoint3d.model.rollout import clip_arrays, seen_points
from genpoint3d.model.shape.mesh import mesh
from genpoint3d.model.shape.ShapeLayers import ShapeLayers
from genpoint3d.model.shape.tools.cubes import EmptyShape, coarse_cube

SEED = 0


def body_at(saved, t, points, feature, side, shown):
    empty = FrameEmpty(np.asarray(saved["depth"][t]), saved["intrinsics"], saved["world_to_cam"][t], side / RESOLUTION * np.sqrt(3) / 2)
    return Body(points, feature, empty, np.asarray(saved["frames"][t]), shown)


def crop_colours(saved, t, shown, world):
    cam = world @ saved["world_to_cam"][t][:3, :3].T + saved["world_to_cam"][t][:3, 3]
    K, (H, W) = saved["intrinsics"], shown.shape
    u = np.clip(np.floor(cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2]).astype(int), 0, W - 1)
    v = np.clip(np.floor(cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2]).astype(int), 0, H - 1)
    _, (nearest_v, nearest_u) = distance_transform_edt(~shown, return_indices=True)
    return np.asarray(saved["frames"][t])[nearest_v[v, u], nearest_u[v, u]]


def imagined(saved, k, layers):
    first = int(np.flatnonzero(saved["seen"][:, k])[0])
    points, shown = seen_points(saved, k, first)
    body = body_at(saved, first, points, np.zeros(FEATURE_SIZE, np.float32), coarse_cube(points).side, shown)
    world, faces = mesh(grid(body, layers, SEED))
    to_body = np.linalg.inv(saved["pose"][first, k])
    return {"vertices": world @ to_body[:3, :3].T + to_body[:3, 3], "faces": faces, "colours": crop_colours(saved, first, shown, world)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="clip folders written by inputs/look_kubric")
    p.add_argument("--weights", required=True, help="3D-Fixer's weights folder")
    p.add_argument("--stages", nargs=2, required=True, help="the taught coarse and fine stages")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layers = ShapeLayers(args.weights).cuda()
    for file in args.stages:
        load_stage(layers, file, False)
    for folder in args.clips:
        saved, made, start = clip_arrays(str(folder)), {}, time.time()
        for k in np.flatnonzero(saved["seen"].any(0)):
            try:
                made |= {f"{name}{k}": value for name, value in imagined(saved, k, layers).items()}
            except EmptyShape:
                print(f"{folder.name} body {k}: empty shape, not tracked", flush=True)
        np.savez(args.out / f"{folder.name}.npz", **made)
        print(f"{folder.name}: {len(made) // 3} imagined meshes in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
