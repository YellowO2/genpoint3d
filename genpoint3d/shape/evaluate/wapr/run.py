"""Step 3 check: WAPR as released, in place of the look: each body estimated on its true mask at its first sight, then WAPR's tracking step (refiners from the last pose give candidates, its scorer picks) on every frame it shows in, all bodies of a frame batched."""

import time

import numpy as np
from wapr import WAPREstimator
from wapr.tracking import track_many_categories_many_instances

from genpoint3d.shape.evaluate.released import bodies, depth_of, main, mask_of, mesh_of, to_world


def tracker(out):
    est = WAPREstimator(device="cuda:0")

    def track_clip(saved, gso):
        K, T, ks = np.asarray(saved["intrinsics"], np.float32), len(saved["seen"]), bodies(saved)
        mesh = dict(zip(ks, est.prepare_meshes([mesh_of(saved, k, gso) for k in ks])))
        diameter = {k: float(np.linalg.norm(mesh[k].extents)) for k in ks}
        first = {k: int(np.flatnonzero(saved["seen"][:, k])[0]) for k in ks}
        rolled = {k: {"poses": np.tile(np.eye(4), (T, 1, 1)), "looked": np.zeros(T, bool)} for k in ks}
        in_cam, seconds, object_frames = {}, {"register": 0.0, "track": 0.0}, {"register": 0, "track": 0}
        for t in range(T):
            rgb, depth = np.asarray(saved["frames"][t]), depth_of(saved, t)
            new = [k for k in ks if first[k] == t]
            shown = [k for k in ks if k in in_cam and saved["inside"][t, k] > 0]
            for step, chosen, call in (
                ("register", new, lambda: est.estimate_many_categories_many_instances(
                    rgb, depth, K, [{"mesh": mesh[k], "diameter_m": diameter[k], "mask": mask_of(saved, k, t)} for k in new])),
                ("track", shown, lambda: track_many_categories_many_instances(
                    est, rgb, depth, K, [{"track_id": int(k), "mesh": mesh[k], "diameter_m": diameter[k], "pose_4x4": in_cam[k]} for k in shown])),
            ):
                if not chosen:
                    continue
                start = time.time()
                for k, result in zip(chosen, call()):
                    in_cam[k] = np.asarray(result["pose_4x4"], np.float64)
                    rolled[k]["poses"][t] = to_world(saved, t, in_cam[k])
                    rolled[k]["looked"][t] = bool(saved["seen"][t, k])
                seconds[step] += time.time() - start
                object_frames[step] += len(chosen)
        print(" ".join(f"{step} {object_frames[step]} object-frames at {seconds[step] / max(object_frames[step], 1):.3f} s each" for step in seconds), flush=True)
        return rolled
    return track_clip


if __name__ == "__main__":
    main(tracker)
