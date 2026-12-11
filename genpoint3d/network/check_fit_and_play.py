"""Step 2 with no network, scored: fit and play on MuJoCo clips, against TAPIP3D on the same clips."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from genpoint3d.harness.clips import MODES, lifted, true_starts, with_inputs, with_mode
from genpoint3d.harness.score import MASKS, apd, gaps, given_frames, masks, paired, score, summary, table, to_first_camera
from genpoint3d.network.appearance import Appearance
from genpoint3d.network.fit_and_play import MIN_POINTS, SHAPES, body_poses, seen_points, tracks, turn_error_deg
from genpoint3d.tools.view import save
from genpoint3d.train.data import mujoco_clip
from genpoint3d.train.data.mujoco_clip import true_meshes


def given_depth(path, clip, source, scaled):
    if source == "true":
        return clip.depth
    dp2 = np.load(Path(source) / f"{path.name}.npy")
    if dp2.shape != clip.depth.shape:
        raise ValueError(f"{path.name}: depth {dp2.shape}, frames {clip.depth.shape}")
    return dp2 * np.median(clip.depth / dp2) if scaled else dp2


def loaded(path, source, start, scaled, mode):
    clip, truth = with_inputs(path, "true")
    clip = replace(clip, depth=given_depth(path, clip, source, scaled))
    clip = replace(clip, query_xyz=true_starts(clip, truth) if start == "true" else lifted(clip))
    return with_mode(clip, truth, mode)


def median_scaled(pred, truth):
    return score(pred, truth.visible, truth.world_to_cam, truth, "estimated", False)


def at_scale_one(pred, truth):
    return score(pred, truth.visible, truth.world_to_cam, truth, "true", False)


WRONG_TURN_DEG, SIDE_REACH, SEEN_SIDE = 45.0, 0.01, 0.5


def per_body(clip, truth, mj, pred, poses):
    world = to_first_camera(truth.tracks, truth.world_to_cam)
    reach = np.where(truth.visible & given_frames(truth), np.abs(truth.tracks[..., 2]), np.linalg.norm(truth.tracks, axis=-1))
    moving_seen = masks(truth, world)["moving_seen"]
    px = np.floor(clip.query_xy).astype(int)
    label = mj.seg[clip.query_t, px[:, 1], px[:, 0]]
    out = {}
    for k, b in enumerate(mj.drawn):
        mask = moving_seen & (label == mj.segment[b])[None]
        if not mask.any():
            continue
        frame_score = {t: [apd(pred, world, mask & (np.arange(len(mask)) == t)[:, None], reach, truth), int(mask[t].sum())]
                       for t in np.flatnonzero(mask.any(1))}
        wrong = [t for t in range(clip.length) if turn_error_deg(poses[t, k, :3, :3], mj.pose[t, b, :3, :3]) > WRONG_TURN_DEG]
        out[k] = dict(n=int(mask.sum()), moving_seen=apd(pred, world, mask, reach, truth), frames={int(t): v for t, v in frame_score.items()},
                      wrong_turn_frames=wrong)
    return out


def body_frame_points(clip, truth, mj, k, t, rng):
    b = mj.drawn[k]
    points, _ = seen_points(mj.seg[t] == mj.segment[b], clip.depth[t], clip.intrinsics, np.linalg.inv(truth.world_to_cam[t]), rng)
    return (points - mj.pose[t, b, :3, 3]) @ mj.pose[t, b, :3, :3]


def side_seen_before(clip, truth, mj, comebacks):
    rng = np.random.default_rng(0)
    for c in comebacks:
        b = mj.drawn[c["k"]]
        before = [t for t in range(c["t"]) if binary_erosion(mj.seg[t] == mj.segment[b]).sum() >= MIN_POINTS]
        now = body_frame_points(clip, truth, mj, c["k"], c["t"], rng)
        seen = cKDTree(np.concatenate([body_frame_points(clip, truth, mj, c["k"], t, rng) for t in before]))
        c["seen_share"] = float(np.mean(seen.query(now)[0] < SIDE_REACH))
    return comebacks


def scored(args, path):
    torch.set_num_threads(1)
    started = time.time()
    clip, truth = loaded(path, args.depth, args.start, not args.raw_depth, args.mode)
    mj = mujoco_clip.load(path, args.gso)
    if args.arm == "true_pose":
        poses, misfit, placing, found, comebacks = mj.pose[:clip.length, mj.drawn], [0.0], [0.0], 0, []
    else:
        appearance = Appearance("cuda") if args.appearance else None
        poses, _, said = body_poses(clip, truth, mj, clip.depth, SHAPES[args.arm], args.beta, appearance, args.true_turn_at_comebacks)
        misfit, placing, found, comebacks = said["misfit"], said["placing"], said["found"], side_seen_before(clip, truth, mj, said["comebacks"])
    pred = tracks(clip, truth, mj, poses)
    save(args.out / f"{clip.name}.npz", pred, truth.visible, *true_meshes(path, args.gso, mj.drawn), truth.world_to_cam[0] @ poses)
    s, one = median_scaled(pred, truth), at_scale_one(pred, truth)
    gaps_mm = dict(fit_gap_mm=1000 * float(np.median(misfit)), placing_gap_mm=1000 * float(np.median(placing)), found_by_look=found)
    (args.out / f"{clip.name}.json").write_text(json.dumps(dict(kind=mj.kind, **gaps_mm, score=s, scale1=one, bodies=per_body(clip, truth, mj, pred, poses),
                                                             comebacks=comebacks)))
    print(clip.name, mj.kind, f"{time.time() - started:.0f} s", {k: round(v, 1) for k, v in gaps_mm.items()},
          {k: round(s[k], 3) for k in MASKS}, "scale 1", {k: round(one[k], 3) for k in MASKS}, flush=True)
    return clip.name, mj.kind, s, one, gaps_mm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--gso", type=Path, required=True)
    p.add_argument("--depth", required=True)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--start", default="depth")
    p.add_argument("--arm", required=True, choices=("true_pose", *SHAPES))
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--appearance", action="store_true")
    p.add_argument("--true-turn-at-comebacks", action="store_true")
    p.add_argument("--raw-depth", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--tapip3d", type=Path)
    p.add_argument("--against", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(d for d in args.clips.iterdir() if (d / "manifest.json").exists() and (d / "render.npz").exists())
    if args.only:
        paths = [d for d in paths if d.name in args.only]
    paths = [d for d in paths if d.name not in args.skip]
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(partial(scored, args), paths))
    per_clip = {name: s for name, _, s, _, _ in done}
    kinds = {name: kind for name, kind, *_ in done}
    rows = {args.arm: summary(list(per_clip.values())), f"{args.arm}, scale 1": summary([d[3] for d in done])}
    for kind in sorted(set(kinds.values())):
        rows[f"  {kind}"] = summary([s for c, s in per_clip.items() if kinds[c] == kind])
    if args.tapip3d:
        theirs = {c: json.loads((args.tapip3d / f"{c}.json").read_text()) for c in per_clip}
        rows["tapip3d"] = summary([t["tapip3d"] for t in theirs.values()])
        rows["tapip3d, scale 1"] = summary([t["tapip3d_scale1"] for t in theirs.values()])
        theirs = {c: t["tapip3d"] for c, t in theirs.items()}
    print(f"{len(per_clip)} clips (skipped {args.skip}), depth {args.depth}, start {args.start}, arm {args.arm}, median over clips: "
          + ", ".join(f"{k} {np.median([d[4][k] for d in done]):.1f}" for k in done[0][4]) + "\n" + table(rows))
    if args.tapip3d:
        print(gaps({"minus tapip3d, paired": paired(per_clip, theirs)}))
    if args.against:
        before = {c: json.loads((args.against / f"{c}.json").read_text())["score"] for c in per_clip}
        print(gaps({f"minus {args.against.name}, paired": paired(per_clip, before)}))
        against = {c: json.loads((args.against / f"{c}.json").read_text()) for c in per_clip}
        print(gaps({f"minus {args.against.name}, scale 1, paired": paired({d[0]: d[3] for d in done}, {c: a["scale1"] for c, a in against.items()})}))
        lost_by_body(args.out, against, per_clip)
    comeback_report([c for name in per_clip for c in json.loads((args.out / f"{name}.json").read_text())["comebacks"]])


def spans(frames):
    frames, out = sorted(frames), []
    for t in frames:
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return " ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out) or "none"


def lost_by_body(out, against, names):
    rows = []
    for name in names:
        ours = json.loads((out / f"{name}.json").read_text())
        for k, body in ours["bodies"].items():
            theirs = against[name]["bodies"][k]["frames"]
            lost = {int(t): (theirs[t][0] - v) * n for t, (v, n) in body["frames"].items()}
            back = [c["t"] for c in ours["comebacks"] if c["k"] == int(k)]
            rows.append((sum(lost.values()), name, k, body, lost, back))
    total = sum(r[0] for r in rows)
    on_wrong = sum(v for r in rows for t, v in r[4].items() if t in r[3]["wrong_turn_frames"])
    print(f"moving seen point-frames {out.name} loses against the reference: {total:.0f}, on frames with a wrong turn (>{WRONG_TURN_DEG:.0f} deg) "
          f"{on_wrong / total:.0%}; the 12 body-clips losing most:")
    for share, name, k, body, lost, back in sorted(rows, key=lambda r: -r[0])[:12]:
        print(f"  {name} body {k}: {share / total:.0%} of the loss, n {body['n']}, moving seen {body['moving_seen']:.3f}; frames losing "
              f"over half: {spans([t for t, v in lost.items() if v > 0.5 * body['frames'][str(t)][1]])}; wrong turn {spans(body['wrong_turn_frames'])}; "
              f"comebacks {spans(back)}")


def comeback_report(comebacks):
    if not comebacks:
        return
    print(f"{len(comebacks)} comebacks, {sum(c['matched'] for c in comebacks)} matched by appearance; turn error of the fit, "
          f"split by the share of the side now seen that was seen before (true poses, within {SIDE_REACH * 100:.0f} cm):")
    for matched in (True, False):
        for side, inside in (("seen before", lambda x: x >= SEEN_SIDE), ("new", lambda x: x < SEEN_SIDE)):
            group = [c for c in comebacks if c["matched"] == matched and inside(c["seen_share"])]
            if group:
                deg = np.array([c["fit_deg"] for c in group])
                print(f"  {'matched' if matched else 'no match'}, {side} (share {'>=' if side == 'seen before' else '<'} {SEEN_SIDE}): {len(group)}, "
                      f"turn error median {np.median(deg):.1f} deg, over {WRONG_TURN_DEG:.0f} deg {np.mean(deg > WRONG_TURN_DEG):.0%}, "
                      f"start error median {np.median([c['start_deg'] for c in group]):.1f} deg")


if __name__ == "__main__":
    main()
