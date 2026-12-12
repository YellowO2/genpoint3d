import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from genpoint3d.data.clips import in_camera, load
from genpoint3d.evaluate.score import STATIC_M, summary, table, transform
from genpoint3d.week14.network.ladder import MOVING_TURN_DEG, at_scale_one, seen_bodies, tracks, turn_error_deg
from genpoint3d.model.shape.make.load_scene import load_scene
from genpoint3d.data.traj_scale import GRAVITY
from genpoint3d.week14.train.data import mujoco_clip
from genpoint3d.week14.train.tools.regress import _carried

GRID = 64
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])
ARMS = ("true shape, true poses", "its shape, true poses", "true shape, true seen poses + law",
        "true shape, its poses + law", "its shape, its poses + law")


def bodies_of(path, gso, twins):
    clip, truth = load(path, "true", "tracking")
    T = clip.length
    if (path / "manifest.json").exists():
        mj = mujoco_clip.load(path, gso)
        bodies = SimpleNamespace(seg=mj.seg[:T], segment=mj.segment, drawn=mj.drawn, pose=mj.pose[:T, mj.drawn], gravity=mj.gravity)
    else:
        scene = load_scene(path, Path(twins) / f"{path.name}.npz")
        scale = clip.frames.shape[1] // scene.segments.shape[1]
        n = len(scene.assets)
        pose = np.tile(np.eye(4), (T, n, 1, 1))
        pose[..., :3, :3], pose[..., :3, 3] = scene.turns[:, :T].swapaxes(0, 1), scene.places[:, :T].swapaxes(0, 1)
        bodies = SimpleNamespace(seg=scene.segments[:T].repeat(scale, 1).repeat(scale, 2), segment=np.arange(1, n + 1), drawn=np.arange(n),
                                 pose=pose, gravity=np.array([0.0, 0.0, -GRAVITY]), names=scene.assets, sizes=scene.sizes)
    moving = (np.linalg.norm(bodies.pose[:, :, :3, 3] - bodies.pose[:1, :, :3, 3], axis=-1).max(0) > STATIC_M) | \
             (turn_error_deg(bodies.pose[..., :3, :3], bodies.pose[:1, ..., :3, :3]).max(0) > MOVING_TURN_DEG)
    return clip, truth, bodies, np.flatnonzero(moving), seen_bodies(bodies, T)


def prep(args):
    out = Path(args.out) / "clips"
    out.mkdir(parents=True, exist_ok=True)
    for path in args.clips[args.part::args.parts]:
        clip, _, bodies, moving, seen = bodies_of(path, args.gso, args.twins)
        keep = moving[seen[:, moving].any(0)]
        depth = np.where(np.isfinite(clip.depth), clip.depth, np.nan).astype(np.float32)
        np.savez(out / f"{path.name}.npz", frames=clip.frames, depth=depth, intrinsics=clip.intrinsics, seg=bodies.seg.astype(np.uint8),
                 body=keep, segment=bodies.segment[bodies.drawn[keep]], seen=seen[:, keep])
        print(f"{path.name}: {len(clip.frames)} frames, {len(moving)} moving bodies, {len(keep)} seen, seen frames {seen[:, keep].sum(0).tolist()}", flush=True)


def polar(linear):
    U, s, Vt = np.linalg.svd(linear)
    return U @ Vt, np.einsum("...ji,...j,...jk->...ik", Vt, s, Vt)


def its_body(saved, k, cam_to_world):
    frames, coords = saved[f"frames{k}"], saved[f"coords{k}"]
    placed = cam_to_world[frames] @ FLIP @ saved[f"matrix{k}"].swapaxes(-1, -2)
    turn, stretch = polar(placed[:, :3, :3])
    size = np.median(stretch, 0)
    canonical = coords[coords[:, 0] == 0, 1:]
    if not len(canonical):
        raise ValueError(f"body {k}: no voxels in its first frame")
    pose = np.tile(np.eye(4), (len(frames), 1, 1))
    pose[:, :3, :3], pose[:, :3, 3] = turn, placed[:, :3, 3]
    return frames, ((canonical + 0.5) / GRID - 0.5) @ size.T, pose, np.abs(np.diag(size)).mean() / GRID


def filled(pose, frames, T, fall):
    good = np.zeros(T, bool)
    good[frames] = True
    R, shift = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    R[frames], shift[frames] = pose[:, :3, :3], pose[:, :3, 3]
    t = lambda x: torch.from_numpy(x)[None, :, None]
    Rt, st, _ = _carried(t(R), t(shift), t(good), torch.zeros(1, 1, 3, dtype=torch.float64), torch.from_numpy(fall)[None],
                         torch.zeros(1, T, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    out = np.tile(np.eye(4), (T, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = Rt[0, :, 0].numpy(), st[0, :, 0].numpy()
    return out


def hits(clip, label, segment, shapes):
    starts = clip.query_xyz.copy()
    K = clip.intrinsics
    for b, (points, poses, voxel) in shapes.items():
        rows = np.flatnonzero(label == segment[b])
        for tq in np.unique(clip.query_t[rows]):
            at = rows[clip.query_t[rows] == tq]
            cam = transform(points, clip.world_to_cam[tq] @ poses[tq])
            uv = cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
            reach = np.maximum(1.0, K[0, 0] * voxel / cam[:, 2])
            gap = np.linalg.norm(uv[None] - clip.query_xy[at, None], axis=-1)
            z = np.where(gap < reach, cam[:, 2], np.inf).min(1)
            z = np.where(np.isfinite(z), z, cam[gap.argmin(1), 2])
            world = transform(in_camera(clip.query_xy[at], z, K), np.linalg.inv(clip.world_to_cam[tq]))
            starts[at] = transform(world, clip.world_to_cam[0])
    return replace(clip, query_xyz=starts)


def linked(pose, true, first):
    return pose @ np.linalg.inv(pose[first]) @ true[first]


def score_clip(path, args):
    clip, truth, bodies, moving, seen = bodies_of(path, args.gso, args.twins)
    saved = np.load(Path(args.out) / "a4d" / f"{path.name}.npz")
    T, true = clip.length, bodies.pose
    cam_to_world = np.linalg.inv(clip.world_to_cam)
    px = np.floor(clip.query_xy).astype(int)
    label = bodies.seg[clip.query_t, px[:, 1], px[:, 0]]
    fall = bodies.gravity / clip.fps ** 2
    true_seen, its, its_shape, true_placed, errors = true.copy(), true.copy(), {}, {}, {"true seen + law": [], "its + law": []}
    for k, b in enumerate(saved["body"]):
        frames, points, pose, voxel = its_body(saved, k, cam_to_world)
        first = int(frames[0])
        true_seen[:, b] = filled(true[frames, b], frames, T, fall)
        its[:, b] = filled(pose, frames, T, fall)
        its_shape[b] = (points, its[:, b], voxel)
        true_placed[b] = (points, true[:, b] @ np.linalg.inv(true[first, b]) @ its[first, b], voxel)
        hidden = ~seen[:, b] & (np.arange(T) > first)
        for name, P in (("true seen + law", true_seen[:, b]), ("its + law", linked(its[:, b], true[:, b], first))):
            cm = 100 * np.linalg.norm(P[:, :3, 3] - true[:, b, :3, 3], axis=-1)
            errors[name].append((cm[hidden], cm[seen[:, b]]))
    rows = {"true shape, true poses": tracks(clip, truth, bodies, true),
            "its shape, true poses": tracks(hits(clip, label, bodies.segment[bodies.drawn], true_placed), truth, bodies, true),
            "true shape, true seen poses + law": tracks(clip, truth, bodies, true_seen),
            "true shape, its poses + law": tracks(clip, truth, bodies, its),
            "its shape, its poses + law": tracks(hits(clip, label, bodies.segment[bodies.drawn], its_shape), truth, bodies, its)}
    scores = {name: at_scale_one(pred, truth) for name, pred in rows.items()}
    lost = int(np.isin(label, bodies.segment[bodies.drawn[np.setdiff1d(moving, saved["body"])]]).sum())
    print(path.name, {k: round(v["moving_seen"], 3) for k, v in scores.items()}, f"{lost} queries on moving bodies 4DAnything never saw", flush=True)
    return scores, errors


def score_all(args):
    done = {path.name: score_clip(path, args) for path in args.clips}
    for kind, names in (("MuJoCo", [n for n in done if n.startswith("mj")]), ("Kubric", [n for n in done if not n.startswith("mj")])):
        if not names:
            continue
        print(f"\n{kind}, {len(names)} clips, true inputs, tracking, scale 1\n" + table({a: summary([done[n][0][a] for n in names]) for a in ARMS}))
        for name in ("true seen + law", "its + law"):
            hidden, seen = (np.concatenate([e[i] for n in names for e in done[n][1][name]]) for i in (0, 1))
            print(f"  pose error, {name}: hidden median {np.median(hidden):.1f} cm (mean {hidden.mean():.1f}, {len(hidden)} body-frames), "
                  f"seen median {np.median(seen):.1f} cm ({len(seen)})")
    (Path(args.out) / "scores.json").write_text(json.dumps({n: d[0] for n, d in done.items()}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prep", "score"])
    p.add_argument("clips", type=Path, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--gso", type=Path)
    p.add_argument("--twins", type=Path)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    prep(args) if args.mode == "prep" else score_all(args)


if __name__ == "__main__":
    main()
