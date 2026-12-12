"""A body tracker's rolled-out poses, hidden frames filled by the law, turned into point tracks by objects_to_points with the same meshes it tracked with, scored."""

import argparse
import json
from pathlib import Path

import numpy as np

from genpoint3d.evaluate.score import objects_to_points, summary, table
from genpoint3d.week14.network.ladder import at_scale_one, pose_errors, pose_report, turn_error_deg
from genpoint3d.model.bodies import bodies_of, filled, linked
from genpoint3d.model.track_clips import meshes


TURNED_DEG = (0, 30, 90, 181)


def per_body(as_true, true, seen, first):
    n = np.arange(true.shape[1])
    after = np.arange(len(true))[:, None] >= first[None]
    turned = turn_error_deg(true[..., :3, :3], true[first, n, None, :3, :3].swapaxes(0, 1))
    turn = turn_error_deg(as_true[..., :3, :3], true[..., :3, :3])
    move = 100 * np.linalg.norm(as_true[..., :3, 3] - true[..., :3, 3], axis=-1)
    return [(turned[after[:, k], k], turn[after[:, k], k], move[after[:, k], k], seen[after[:, k], k]) for k in n]


def turned_report(name, bodies):
    print(f"{name}: per body, by its turn since first sight (deg): seen frames' median turn error deg / move error cm")
    for clip, k, (turned, turn, move, seen) in bodies:
        print(f"  {clip} body {k:2d}: turned up to {turned.max():5.1f}, seen {int(seen.sum()):3d} frames {np.median(turn[seen]) if seen.any() else np.nan:5.1f} / "
              f"{np.median(move[seen]) if seen.any() else np.nan:5.1f}, hidden {int((~seen).sum()):3d}")
    turned, turn, move, seen = (np.concatenate(x) for x in zip(*[b for _, _, b in bodies]))
    for low, high in zip(TURNED_DEG, TURNED_DEG[1:]):
        for where, mask in (("seen", seen), ("hidden", ~seen)):
            chosen = mask & (turned >= low) & (turned < high)
            if chosen.any():
                print(f"  turned {low:3d}-{high:3d} {where:6s} {int(chosen.sum()):6d} body-frames: turn median {np.median(turn[chosen]):5.1f} deg, "
                      f"move median {np.median(move[chosen]):5.1f} cm", flush=True)


def score_clip(path, rolled_file, twins, gso, imagined):
    clip, truth, bodies, moving, seen = bodies_of(path, None, twins)
    saved = np.load(rolled_file)
    T, true = clip.length, bodies.pose
    poses = np.tile(np.eye(4), (T, len(bodies.drawn), 1, 1))
    fall = bodies.gravity / clip.fps ** 2
    for k in saved["found"]:
        frames = np.flatnonzero(saved[f"good{k}"])
        poses[:, k] = filled(saved[f"pose{k}"][frames], frames, T, fall)
    found = saved["found"]
    shapes = meshes({"names": bodies.names, "sizes": bodies.sizes, "seen": seen}, gso, imagined)
    pred = objects_to_points(clip, {k: shapes[k] for k in found}, poses)
    first = seen[:, found].argmax(0)
    as_true = np.stack([linked(poses[:, k], true[:, k], f) for k, f in zip(found, first)], 1)
    return at_scale_one(pred, truth), pose_errors(as_true, true[:, found], seen[:, found]), \
        [(path.name, k, b) for k, b in zip(found, per_body(as_true, true[:, found], seen[:, found], first))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="the Kubric clip folders")
    p.add_argument("--twins", required=True, help="folder of the clips' MOVi-F objects")
    p.add_argument("--gso", required=True)
    p.add_argument("--imagined", type=Path, help="folder of the imagined meshes it tracked with; none: the true meshes")
    p.add_argument("--out", required=True, type=Path, help="the rollout's folder")
    p.add_argument("--name", required=True)
    args = p.parse_args()
    done = {path.name: score_clip(path, args.out / "rolled" / f"{path.name}.npz", args.twins, args.gso, args.imagined and args.imagined / f"{path.name}.npz") for path in args.clips}
    scores = summary([d[0] for d in done.values()])
    print(f"{len(done)} clips, true inputs, tracking, scale 1\n" + table({args.name: scores}))
    pose_report({args.name: [d[1] for d in done.values()]})
    turned_report(args.name, [b for d in done.values() for b in d[2]])
    (args.out / "scores.json").write_text(json.dumps({"summary": scores, "clips": {n: d[0] for n, d in done.items()}}, indent=1))


if __name__ == "__main__":
    main()
