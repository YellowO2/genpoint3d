"""Step 3 check: a released pose tracker in place of the look, on clips written by look.prep, true inputs: each body's true GSO mesh, its true mask once at first sight, then tracked on every frame it shows in."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from genpoint3d.shape.look.rollout import clip_arrays, save_rolled
from genpoint3d.tools.kubric_models import FINE, fetch


def mesh_of(saved, k, gso):
    mesh = trimesh.load(fetch(str(saved["names"][k]), Path(gso)) / FINE, force="mesh")
    mesh.apply_scale(float(saved["sizes"][k]) / mesh.extents.max())
    return mesh


def depth_of(saved, t):
    return np.nan_to_num(np.asarray(saved["depth"][t]), nan=0.0, posinf=0.0, neginf=0.0)


def mask_of(saved, k, t):
    return np.asarray(saved["seg"][t]) == saved["segment"][k]


def to_world(saved, t, in_cam):
    return np.linalg.inv(saved["world_to_cam"][t]) @ in_cam


def bodies(saved):
    return np.flatnonzero(saved["seen"].any(0))


def main(tracker):
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="clip folders written by look.prep")
    p.add_argument("--gso", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    (args.out / "rolled").mkdir(parents=True, exist_ok=True)
    track_clip = tracker(args.out)
    for folder in args.clips:
        rolled = track_clip(clip_arrays(str(folder)), args.gso)
        save_rolled(rolled, args.out / "rolled" / f"{folder.name}.npz")
        print(f"{folder.name}: {len(rolled)} bodies, seen frames tracked {[int(b['looked'].sum()) for b in rolled.values()]}", flush=True)
