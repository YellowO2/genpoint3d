"""Step 3 check: FoundationPose's tracking as released, model-based, in place of the look: each body started at its true pose at its first sight, then tracked on every frame it shows in, one body at a time."""

import json
import logging
import time
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import estimater
import torch
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

from genpoint3d.shape.evaluate.released import depth_of, first_sight, main, start_pose, to_world

TABLETOP_SHRINK = 10.0


def tabletop_depth_filters():
    for name in ("erode_depth", "bilateral_filter_depth"):
        released = getattr(estimater, name)
        setattr(estimater, name, lambda depth, released=released, **kw: released(depth / TABLETOP_SHRINK, **kw) * TABLETOP_SHRINK)


def tracked(saved, k, mesh, est):
    K, T = saved["intrinsics"], len(saved["seen"])
    est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
    first = first_sight(saved, k)
    to_centred = torch.linalg.inv(est.get_tf_to_centered_mesh())
    est.pose_last = torch.as_tensor(start_pose(saved, k), device="cuda", dtype=torch.float) @ to_centred
    poses, good = np.tile(np.eye(4), (T, 1, 1)), np.zeros(T, bool)
    poses[first], good[first] = saved["pose"][first, k], True
    shown = [t for t in range(first + 1, T) if saved["inside"][t, k] > 0]
    start = time.time()
    for t in shown:
        poses[t] = to_world(saved, t, est.track_one(rgb=np.asarray(saved["frames"][t]), depth=depth_of(saved, t), K=K, iteration=2))
        good[t] = bool(saved["seen"][t, k])
    print(f"body {k}: from frame {first}, tracked {len(shown)} frames at {(time.time() - start) / max(len(shown), 1):.3f} s a frame", flush=True)
    return {"poses": poses, "looked": good}


def tracker(args):
    logging.getLogger().setLevel(logging.WARNING)
    tabletop_depth_filters()
    est = None
    refiner = PoseRefinePredictor()
    if args.refiner:
        far = {name: bins["over 20 cm"] for name, bins in json.loads((Path(args.refiner).parent / "val_bins.json").read_text()).items()}
        if far["best"]["loss"] > far["released"]["loss"]:
            raise SystemExit(f"the tuned refiner is worse than the released one on val starts over 20 cm off, so it is not scored: {far}")
        refiner.model.load_state_dict(torch.load(args.refiner))

    def track_clip(saved, meshes):
        nonlocal est
        rolled = {}
        for k, mesh in meshes.items():
            if est is None:
                est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                                     refiner=refiner, glctx=dr.RasterizeCudaContext(), debug_dir=str(args.out / "debug"))
            rolled[k] = tracked(saved, k, mesh, est)
        return rolled
    return track_clip


if __name__ == "__main__":
    main(tracker)
