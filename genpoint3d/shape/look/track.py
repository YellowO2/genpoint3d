"""Step 3 look's tracks: each query lifted by its depth into the body its pixel shows, carried by the rolled-out poses, hidden frames filled by the law, scored by the harness."""

import argparse
import json
from pathlib import Path

import numpy as np

from genpoint3d.harness.score import summary, table
from genpoint3d.network.ladder import at_scale_one, pose_errors, pose_report, tracks
from genpoint3d.shape.evaluate.four_anything.main import bodies_of, filled, linked


def score_clip(path, rolled_file, twins):
    clip, truth, bodies, moving, seen = bodies_of(path, None, twins)
    saved = np.load(rolled_file)
    T, true = clip.length, bodies.pose
    poses = np.tile(np.eye(4), (T, len(bodies.drawn), 1, 1))
    fall = bodies.gravity / clip.fps ** 2
    for k in saved["found"]:
        frames = np.flatnonzero(saved[f"good{k}"])
        poses[:, k] = filled(saved[f"pose{k}"][frames], frames, T, fall)
    pred = tracks(clip, truth, bodies, poses)
    found = saved["found"]
    first = seen[:, found].argmax(0)
    as_true = np.stack([linked(poses[:, k], true[:, k], f) for k, f in zip(found, first)], 1)
    return at_scale_one(pred, truth), pose_errors(as_true, true[:, found], seen[:, found])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="the harness's clip folders")
    p.add_argument("--twins", required=True, help="folder of the clips' MOVi-F objects")
    p.add_argument("--out", required=True, type=Path, help="the rollout's folder")
    p.add_argument("--name", required=True)
    args = p.parse_args()
    done = {path.name: score_clip(path, args.out / "rolled" / f"{path.name}.npz", args.twins) for path in args.clips}
    scores = summary([d[0] for d in done.values()])
    print(f"{len(done)} clips, true inputs, tracking, scale 1\n" + table({args.name: scores}))
    pose_report({args.name: [d[1] for d in done.values()]})
    (args.out / "scores.json").write_text(json.dumps({"summary": scores, "clips": {n: d[0] for n, d in done.items()}}, indent=1))


if __name__ == "__main__":
    main()
