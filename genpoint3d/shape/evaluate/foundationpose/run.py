"""Step 3 check: FoundationPose as released, model-based, in place of the look: each body registered on its true mask at its first sight, then tracked on every frame it shows in, from true RGB, depth and camera with its true GSO mesh."""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import trimesh
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

from genpoint3d.shape.look.rollout import clip_arrays, save_rolled
from genpoint3d.tools.kubric_models import FINE, fetch


def mesh_of(name, size, gso):
    mesh = trimesh.load(fetch(name, Path(gso)) / FINE)
    mesh.apply_scale(size / mesh.extents.max())
    return mesh


def tracked(saved, k, est, gso, register_iter, track_iter):
    K, T = saved["intrinsics"], len(saved["seen"])
    mesh = mesh_of(str(saved["names"][k]), float(saved["sizes"][k]), gso)
    est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
    depth = lambda t: np.nan_to_num(np.asarray(saved["depth"][t]), nan=0.0, posinf=0.0, neginf=0.0)
    world = lambda t, in_cam: np.linalg.inv(saved["world_to_cam"][t]) @ in_cam
    first = int(np.flatnonzero(saved["seen"][:, k])[0])
    poses, good = np.tile(np.eye(4), (T, 1, 1)), np.zeros(T, bool)
    start = time.time()
    poses[first] = world(first, est.register(K=K, rgb=np.asarray(saved["frames"][first]), depth=depth(first),
                                             ob_mask=np.asarray(saved["seg"][first]) == saved["segment"][k], iteration=register_iter))
    good[first] = True
    registered, start = time.time() - start, time.time()
    shown = [t for t in range(first + 1, T) if saved["inside"][t, k] > 0]
    for t in shown:
        poses[t] = world(t, est.track_one(rgb=np.asarray(saved["frames"][t]), depth=depth(t), K=K, iteration=track_iter))
        good[t] = bool(saved["seen"][t, k])
    print(f"body {k}: registered at frame {first} in {registered:.2f} s, tracked {len(shown)} frames at {(time.time() - start) / max(len(shown), 1):.3f} s a frame",
          flush=True)
    return {"poses": poses, "looked": good}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path, help="clip folders written by look.prep")
    p.add_argument("--gso", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--register-iter", type=int, default=5)
    p.add_argument("--track-iter", type=int, default=2)
    args = p.parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    (args.out / "rolled").mkdir(parents=True, exist_ok=True)
    est = None
    for folder in args.clips:
        saved = clip_arrays(str(folder))
        rolled = {}
        for k in np.flatnonzero(saved["seen"].any(0)):
            if est is None:
                mesh = mesh_of(str(saved["names"][k]), float(saved["sizes"][k]), args.gso)
                est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                                     refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(), debug_dir=str(args.out / "debug"))
            rolled[k] = tracked(saved, k, est, args.gso, args.register_iter, args.track_iter)
        save_rolled(rolled, args.out / "rolled" / f"{folder.name}.npz")
        print(f"{folder.name}: {len(rolled)} bodies, seen frames tracked {[int(b['looked'].sum()) for b in rolled.values()]}", flush=True)


if __name__ == "__main__":
    main()
