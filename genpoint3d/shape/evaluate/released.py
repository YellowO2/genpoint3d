"""Step 3 check: a released pose tracker in place of the look, on clips written by look.prep, true inputs: each body's true GSO mesh or its imagined one, started at its true pose at first sight, then tracked on every frame it shows in."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from genpoint3d.shape.look.rollout import clip_arrays, save_rolled
from genpoint3d.tools.kubric_models import FINE, fetch


def true_mesh(saved, k, gso):
    mesh = trimesh.load(fetch(str(saved["names"][k]), Path(gso)) / FINE, force="mesh")
    mesh.apply_scale(float(saved["sizes"][k]) / mesh.extents.max())
    return mesh


def meshes(saved, gso, imagined):
    if imagined is None:
        return {k: true_mesh(saved, k, gso) for k in np.flatnonzero(saved["seen"].any(0))}
    made = np.load(imagined)
    return {int(name[8:]): trimesh.Trimesh(made[name], made[f"faces{name[8:]}"], vertex_colors=made[f"colours{name[8:]}"])
            for name in made.files if name.startswith("vertices")}


def first_sight(saved, k):
    return int(np.flatnonzero(saved["seen"][:, k])[0])


def start_pose(saved, k):
    t = first_sight(saved, k)
    return saved["world_to_cam"][t] @ saved["pose"][t, k]


def depth_of(saved, t):
    return np.nan_to_num(np.asarray(saved["depth"][t]), nan=0.0, posinf=0.0, neginf=0.0)


def to_world(saved, t, in_cam):
    return np.linalg.inv(saved["world_to_cam"][t]) @ in_cam


def main(tracker):
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="clip folders written by look.prep")
    p.add_argument("--gso", required=True)
    p.add_argument("--imagined", type=Path, help="folder of imagined meshes written by evaluate.imagined; none: the true meshes")
    p.add_argument("--refiner", help="FoundationPose's refiner fine-tuned by its tune; none: as released")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    (args.out / "rolled").mkdir(parents=True, exist_ok=True)
    track_clip = tracker(args)
    for folder in args.clips:
        saved = clip_arrays(str(folder))
        rolled = track_clip(saved, meshes(saved, args.gso, args.imagined and args.imagined / f"{folder.name}.npz"))
        save_rolled(rolled, args.out / "rolled" / f"{folder.name}.npz")
        print(f"{folder.name}: {len(rolled)} bodies, seen frames tracked {[int(b['looked'].sum()) for b in rolled.values()]}", flush=True)
