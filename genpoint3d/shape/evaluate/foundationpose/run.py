"""Step 3 check: FoundationPose as released, model-based, in place of the look: each body registered on its true mask at its first sight, then tracked on every frame it shows in, one body at a time."""

import logging
import time

import numpy as np
import nvdiffrast.torch as dr
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

from genpoint3d.shape.evaluate.released import bodies, depth_of, main, mask_of, mesh_of, to_world


def tracked(saved, k, mesh, est):
    K, T = saved["intrinsics"], len(saved["seen"])
    est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
    first = int(np.flatnonzero(saved["seen"][:, k])[0])
    poses, good = np.tile(np.eye(4), (T, 1, 1)), np.zeros(T, bool)
    start = time.time()
    poses[first] = to_world(saved, first, est.register(K=K, rgb=np.asarray(saved["frames"][first]), depth=depth_of(saved, first),
                                                       ob_mask=mask_of(saved, k, first), iteration=5))
    good[first] = True
    registered, start = time.time() - start, time.time()
    shown = [t for t in range(first + 1, T) if saved["inside"][t, k] > 0]
    for t in shown:
        poses[t] = to_world(saved, t, est.track_one(rgb=np.asarray(saved["frames"][t]), depth=depth_of(saved, t), K=K, iteration=2))
        good[t] = bool(saved["seen"][t, k])
    print(f"body {k}: registered at frame {first} in {registered:.2f} s, tracked {len(shown)} frames at {(time.time() - start) / max(len(shown), 1):.3f} s a frame",
          flush=True)
    return {"poses": poses, "looked": good}


def tracker(out):
    logging.getLogger().setLevel(logging.WARNING)
    est = None

    def track_clip(saved, gso):
        nonlocal est
        rolled = {}
        for k in bodies(saved):
            mesh = mesh_of(saved, k, gso)
            if est is None:
                est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                                     refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(), debug_dir=str(out / "debug"))
            rolled[k] = tracked(saved, k, mesh, est)
        return rolled
    return track_clip


if __name__ == "__main__":
    main(tracker)
