"""Step 3 check, ShapeR's input: each test body as ShapeR's own sample (points in a gravity-up box, posed grey views, point masks, caption) from true depth or Depth Pro 2 depth, its first 3 frames (the body partly seen) or all its frames."""

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import DBSCAN

from genpoint3d.harness.clips import kubric
from genpoint3d.shape.make.depth_pro_2 import depth_pro_2
from genpoint3d.shape.make.fused_points import fused_points
from genpoint3d.shape.make.load_scene import load_scene
from genpoint3d.shape.make.seen_bodies import MIN_PIXELS, seen_bodies
from genpoint3d.shape.make.SeenBody import SeenBody

EARLY_FRAMES, SMALLEST_PX = 3, 20
POINTS = 1024
VISIBLE_SHARE = 0.03
EVIDENCE = ("early", "all")
OUTLIER_BOX, OUTLIER_EPS, OUTLIER_MIN = 0.9, 0.1, 8


def farthest(points, count):
    chosen = [0]
    gap = np.linalg.norm(points - points[0], axis=1)
    for _ in range(min(count, len(points)) - 1):
        chosen.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def caption(asset, gso):
    meta = json.loads((Path(gso) / asset / "data.json").read_text())["metadata"]
    if not meta["category"].strip() or not meta["description"].strip():
        raise ValueError(f"{asset}: blank GSO category or description {meta}")
    return f"{meta['category'].lower()}, {meta['description'].splitlines()[0].lower()}"


def pixel_extent(inside):
    sides = []
    for frame in inside:
        v, u = np.nonzero(frame)
        sides.append(max(v.max() - v.min(), u.max() - u.min()) + 1)
    return float(np.median(sides))


def only(seen, frames):
    inside = np.zeros_like(seen.inside)
    inside[frames] = seen.inside[frames]
    return SeenBody(seen.index, inside, len(frames))


def without_outliers(points):
    scale = OUTLIER_BOX / ((points.max(0) - points.min(0)).max() / 2)
    kept = points[DBSCAN(eps=OUTLIER_EPS, min_samples=OUTLIER_MIN).fit(points * scale).labels_ != -1]
    print(f"  outlier filter kept {len(kept)} of {len(points)} points", flush=True)
    return kept


def model_points(scene, seen, frames, filtered):
    body = fused_points(scene, only(seen, frames)).astype(np.float64)
    turn = scene.turns[seen.index, frames[0]]
    upright = body @ turn.T
    if filtered:
        upright = without_outliers(upright)
    centre = (upright.max(0) + upright.min(0)) / 2
    points = upright - centre
    bounds = (points.max(0) - points.min(0)) / 2
    return farthest(points, POINTS), bounds, turn, centre


def views(scene, frames_rgb, seen, frames, points, turn, centre):
    scale = scene.depth.shape[1] // scene.segments.shape[1]
    H, W = scene.depth.shape[1:]
    K = np.eye(4)
    K[:3, :3] = scene.intrinsics
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    reach = VISIBLE_SHARE * 2 * np.abs(points).max()
    images, cameras, uvs, visible = [], [], [], []
    for t in frames:
        world_from_model = np.eye(4)
        world_from_model[:3, :3] = scene.turns[seen.index, t] @ turn.T
        world_from_model[:3, 3] = scene.places[seen.index, t] + world_from_model[:3, :3] @ centre
        cam_from_model = scene.world_to_cam[t] @ world_from_model
        cam = points @ cam_from_model[:3, :3].T + cam_from_model[:3, 3]
        uv = cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (cam[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        mask = (scene.segments[t] == seen.index + 1).repeat(scale, 0).repeat(scale, 1)
        ok[ok] &= mask[v[ok], u[ok]] & (np.abs(cam[ok, 2] - scene.depth[t, v[ok], u[ok]]) < reach)
        images.append(png(np.asarray(Image.fromarray(frames_rgb[t]).convert("L"))))
        cameras.append(cam_from_model)
        uvs.append(torch.from_numpy(uv[ok].astype(np.float32)))
        visible.append(torch.from_numpy(points[ok].astype(np.float32)))
    return images, np.stack(cameras), K, uvs, visible


def write_body(scene, frames_rgb, seen, frames, text, out, filtered):
    points, bounds, turn, centre = model_points(scene, seen, frames, filtered)
    images, cameras, K, uvs, visible = views(scene, frames_rgb, seen, frames, points, turn, centre)
    sample = {"points_model": torch.from_numpy(points.astype(np.float32)), "bounds": torch.from_numpy(bounds.astype(np.float32)),
              "inv_dist_std": torch.zeros(len(points)), "dist_std": torch.zeros(len(points)), "image_data": images,
              "Ts_camera_model": torch.from_numpy(cameras.astype(np.float32)), "camera_params": [K.astype(np.float32)] * len(frames),
              "object_point_projections": uvs, "visible_points_model": visible, "is_ariagen2": True, "caption": text}
    with open(out.with_suffix(".pkl"), "wb") as f:
        pickle.dump(sample, f)
    np.savez(out.with_suffix(".npz"), points=points, turn=turn, centre=centre, frames=frames, seen_points=np.array([len(x) for x in visible]))
    print(f"{out.parent.name} {out.name}: {len(frames)} frames, {len(points)} points, seen per frame {[len(x) for x in visible]}, '{text}'", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kubric", type=Path, required=True)
    p.add_argument("--twins", type=Path, required=True)
    p.add_argument("--gso", type=Path, required=True)
    p.add_argument("--names", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=Path, help="Depth Pro 2 depth of the clips, scaled to the true depth's median a clip, with ShapeR's DBSCAN outlier filter; none: true depth")
    args = p.parse_args()
    names = args.names.read_text().split()
    for clip in sorted({n.split("_")[0] for n in names}):
        scene = load_scene(args.kubric / clip, args.twins / f"{clip}.npz")
        frames_rgb = kubric(args.kubric / clip)[0].frames
        given = depth_pro_2(scene, args.depth) if args.depth else scene
        for seen in seen_bodies(scene):
            name = f"{clip}_{seen.index:02d}"
            if name not in names:
                continue
            used = np.nonzero(seen.inside.sum((1, 2)) >= MIN_PIXELS)[0]
            px = pixel_extent(seen.inside[used])
            if px < SMALLEST_PX:
                print(f"{name}: {px:.0f} px, under {SMALLEST_PX} px, left out", flush=True)
                continue
            folder = args.out / "bodies" / name
            folder.mkdir(parents=True, exist_ok=True)
            asset, size = scene.assets[seen.index], float(scene.sizes[seen.index])
            np.savez(folder / "body.npz", asset=asset, size=size, px=px, seen_all=fused_points(scene, seen), seen_early=fused_points(scene, only(seen, used[:EARLY_FRAMES])))
            measured = SeenBody(seen.index, seen.inside & np.isfinite(given.depth), seen.frames)
            if measured.inside.sum() < seen.inside.sum():
                print(f"{name}: {seen.inside.sum() - measured.inside.sum()} of {seen.inside.sum()} body pixels infinitely far in the given depth, left out", flush=True)
            for evidence in EVIDENCE:
                frames = used if evidence == "all" else used[:EARLY_FRAMES]
                write_body(given, frames_rgb, measured, frames, caption(asset, args.gso), folder / evidence, args.depth is not None)


if __name__ == "__main__":
    main()
