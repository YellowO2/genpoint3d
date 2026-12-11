"""Step 2, look: each body's pose while seen from TAPIP3D tracks of points picked on its own mask, a rigid fit from the
anchor (the points in the body's frame) to where they are tracked now; scored against raw TAPIP3D and true poses."""

import argparse
import json
import os
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion

from genpoint3d.harness.clips import in_camera
from genpoint3d.harness.score import STATIC_M, gaps, paired, summary, table, transform
from genpoint3d.network.check_fit_and_play import at_scale_one, loaded
from genpoint3d.network.fit import LEAST_INLIERS, anchored_fit
from genpoint3d.network.fit_and_play import MIN_POINTS, body_poses, tracks, true_shape, turn_error_deg
from genpoint3d.train.data.mujoco_clip import true_meshes
from genpoint3d.tools.view import save
from genpoint3d.train.data import mujoco_clip

PER_BODY, REQUERY = 64, 10
MOVING_TURN_DEG, WRONG_DEG = 5.0, 30.0
FIT_AND_PLAY = "fit and play, tracked points"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def body_queries(clip, mj, rng):
    rows = []
    for k, b in enumerate(mj.drawn):
        seen = [t for t in range(len(clip.frames)) if binary_erosion(mj.seg[t] == mj.segment[b]).sum() >= MIN_POINTS]
        asked = []
        for t in seen:
            if not asked or t >= asked[-1] + REQUERY:
                asked.append(t)
        for t in asked:
            v, u = np.nonzero(binary_erosion(mj.seg[t] == mj.segment[b]))
            pick = rng.choice(len(v), min(PER_BODY, len(v)), replace=False)
            xy = np.stack([u[pick] + 0.5, v[pick] + 0.5], 1)
            cam = in_camera(xy, clip.depth[t][v[pick], u[pick]].astype(np.float64), clip.intrinsics)
            world = transform(cam, np.linalg.inv(clip.world_to_cam[t]))
            rows.append((np.full(len(pick), t), xy, transform(world, clip.world_to_cam[0]), np.full(len(pick), k)))
    t, xy, xyz, body = (np.concatenate(x) for x in zip(*rows))
    return t, xy, xyz, body


def tapip3d_model(ref_repo):
    os.chdir(ref_repo)
    sys.path[:0] = [str(ref_repo), str(SCRIPTS)]
    sys.modules["sophuspy"] = types.ModuleType("sophuspy")
    from check_tapip3d_on_harness import tapip3d_prediction
    from datasets.data_ops import _filter_one_depth
    from utils.inference_utils import inference, load_model, resize_depth_bilinear
    model = load_model("checkpoints/tapip3d_final.pth").to("cuda")
    model.set_image_size(model.image_size)
    return lambda clip: tapip3d_prediction(model, (inference, resize_depth_bilinear, _filter_one_depth), clip, torch.device("cuda"), 6, 16)


def tracked(predict, clip, mj, out, raw_out):
    q_t, q_xy, q_xyz, body = body_queries(clip, mj, np.random.default_rng(0))
    asked = replace(clip, query_t=np.concatenate([clip.query_t, q_t]), query_xy=np.concatenate([clip.query_xy, q_xy]),
                    query_xyz=np.concatenate([clip.query_xyz, q_xyz]))
    pred, visible = predict(asked)
    n = len(clip.query_t)
    save(raw_out, pred[:, :n], visible[:, :n])
    np.savez(out, tracks=pred[:, n:], visible=visible[:, n:], query_t=q_t, body=body)


def anchored_poses(clip, truth, mj, saved):
    T, B = clip.length, len(mj.drawn)
    world = transform(saved["tracks"], np.linalg.inv(truth.world_to_cam[0]))
    q_t, body, visible = saved["query_t"], saved["body"], saved["visible"].astype(bool)
    poses = np.tile(np.eye(4), (T, B, 1, 1))
    inliers = np.zeros((T, B), int)
    rng = np.random.default_rng(0)
    for k, b in enumerate(mj.drawn):
        mine = np.flatnonzero(body == k)
        if not len(mine):
            continue
        first = int(q_t[mine].min())
        local = np.full((len(mine), 3), np.nan)
        poses[:first + 1, k] = mj.pose[first, b]
        for t in range(first, T):
            if t > first:
                use = visible[t, mine] & ~np.isnan(local[:, 0])
                fit, inliers[t, k] = anchored_fit(local[use], world[t, mine[use]], poses[t - 1, k], rng)
                poses[t, k] = fit if inliers[t, k] >= LEAST_INLIERS else poses[t - 1, k]
            new = q_t[mine] == t
            inliers[t, k] = inliers[t, k] if t > first else int(new.sum())
            local[new] = (world[t, mine[new]] - poses[t, k, :3, 3]) @ poses[t, k, :3, :3]
    return poses, inliers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--gso", type=Path, required=True)
    p.add_argument("--mode", required=True, choices=("tracking",))
    p.add_argument("--ref-repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    clips_dir, gso, out = args.clips.resolve(), args.gso.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(d for d in clips_dir.iterdir() if (d / "manifest.json").exists() and (d / "render.npz").exists())
    paths = [d for d in paths if not args.only or d.name in args.only]
    predict = None
    rows = {"tapip3d": {}, "anchored rigid fit": {}, FIT_AND_PLAY: {}, "true poses": {}}
    errors = {"anchored rigid fit": [], FIT_AND_PLAY: []}
    for path in paths:
        clip, truth = loaded(path, "true", "depth", True, args.mode)
        mj = mujoco_clip.load(path, gso)
        saved_at, raw_at = out / f"{path.name}.npz", out / f"{path.name}_tapip3d.npz"
        if not raw_at.exists():
            predict = predict or tapip3d_model(args.ref_repo.resolve())
            tracked(predict, clip, mj, saved_at, raw_at)
        saved = np.load(saved_at)
        poses, inliers = anchored_poses(clip, truth, mj, saved)
        rows["tapip3d"][path.name] = at_scale_one(np.load(raw_at)["tracks"], truth)
        rows["anchored rigid fit"][path.name] = at_scale_one(tracks(clip, truth, mj, poses), truth)
        world = transform(saved["tracks"], np.linalg.inv(truth.world_to_cam[0]))
        played, _, said = body_poses(clip, truth, mj, clip.depth, true_shape,
                                     point_tracks=(world, saved["visible"].astype(bool), saved["query_t"], saved["body"]))
        pred = tracks(clip, truth, mj, played)
        save(out / f"{path.name}_fit_and_play.npz", pred, truth.visible, *true_meshes(path, gso, mj.drawn), truth.world_to_cam[0] @ played)
        rows[FIT_AND_PLAY][path.name] = at_scale_one(pred, truth)
        rows["true poses"][path.name] = at_scale_one(tracks(clip, truth, mj, mj.pose[:clip.length, mj.drawn]), truth)
        seen = np.array([[binary_erosion(mj.seg[t] == mj.segment[b]).sum() >= MIN_POINTS for b in mj.drawn] for t in range(clip.length)])
        errors["anchored rigid fit"].append(pose_errors(poses, mj.pose[:clip.length, mj.drawn], seen))
        errors[FIT_AND_PLAY].append(pose_errors(played, mj.pose[:clip.length, mj.drawn], seen))
        print(path.name, mj.kind, {n: round(r[path.name]["moving_seen"], 3) for n, r in rows.items()},
              f"seen body-frames played for want of inliers: held {np.mean(inliers[seen] < LEAST_INLIERS):.0%}, fit and play {np.mean(said['inliers'][seen] < LEAST_INLIERS):.0%}", flush=True)
    report(rows, args.mode)
    pose_report(errors)
    if args.reference:
        names = [n for n in rows["tapip3d"] if (args.reference / f"{n}.json").exists()]
        rows = {n: {c: r[c] for c in names} for n, r in rows.items()}
        rows[f"fit and play ({args.reference.name})"] = {c: json.loads((args.reference / f"{c}.json").read_text())["scale1"] for c in names}
        report(rows, args.mode)


def pose_errors(poses, true, seen):
    moving = (np.linalg.norm(true[:, :, :3, 3] - true[:1, :, :3, 3], axis=-1).max(0) > STATIC_M) | \
             (turn_error_deg(true[..., :3, :3], true[:1, :, :3, :3]).max(0) > MOVING_TURN_DEG)
    turn = turn_error_deg(poses[..., :3, :3], true[..., :3, :3])[:, moving]
    move = 100 * np.linalg.norm(poses[..., :3, 3] - true[..., :3, 3], axis=-1)[:, moving]
    return turn.ravel(), move.ravel(), seen[:, moving].ravel()


def pose_report(errors):
    print(f"pose error of moving bodies against the true pose (body-frames; over {WRONG_DEG:.0f} deg is a wrong turn)")
    for name, parts in errors.items():
        turn, move, seen = (np.concatenate(x) for x in zip(*parts))
        for where, mask in (("seen", seen), ("hidden", ~seen)):
            print(f"  {name:30s} {where:6s} {len(parts):2d} clips {int(mask.sum()):6d} body-frames: turn median {np.median(turn[mask]):5.1f} deg, "
                  f"over {WRONG_DEG:.0f} deg {np.mean(turn[mask] > WRONG_DEG):4.0%}; move median {np.median(move[mask]):5.1f} cm, "
                  f"over 5 cm {np.mean(move[mask] > 5):4.0%}", flush=True)


def report(rows, mode):
    print(f"{len(rows['tapip3d'])} clips, true inputs, mode {mode}, scale 1\n" + table({n: summary(list(r.values())) for n, r in rows.items()}))
    print(gaps({f"{FIT_AND_PLAY} minus {n}, paired": paired(rows[FIT_AND_PLAY], r) for n, r in rows.items() if n != FIT_AND_PLAY}))


if __name__ == "__main__":
    main()
