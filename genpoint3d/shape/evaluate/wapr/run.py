"""Step 3 check: WAPR's tracking as released, in place of the look: each body started at its true pose at its first sight, then WAPR's tracking step (refiners from the last pose give candidates, its scorer picks) on every frame it shows in, all bodies of a frame batched."""

import time

import numpy as np
from wapr import WAPREstimator
from wapr.tracking import track_many_categories_many_instances

from genpoint3d.shape.evaluate.released import depth_of, first_sight, main, start_pose, to_world


def tracker(args):
    est = WAPREstimator(device="cuda:0")

    def track_clip(saved, meshes):
        K, T, ks = np.asarray(saved["intrinsics"], np.float32), len(saved["seen"]), list(meshes)
        mesh = dict(zip(ks, est.prepare_meshes([meshes[k] for k in ks])))
        diameter = {k: float(np.linalg.norm(mesh[k].extents)) for k in ks}
        first = {k: first_sight(saved, k) for k in ks}
        rolled = {k: {"poses": np.tile(np.eye(4), (T, 1, 1)), "looked": np.zeros(T, bool)} for k in ks}
        in_cam, seconds, object_frames = {}, 0.0, 0
        for t in range(T):
            for k in ks:
                if first[k] == t:
                    in_cam[k] = start_pose(saved, k)
                    rolled[k]["poses"][t], rolled[k]["looked"][t] = saved["pose"][t, k], True
            shown = [k for k in ks if first[k] < t and saved["inside"][t, k] > 0]
            if not shown:
                continue
            start = time.time()
            results = track_many_categories_many_instances(
                est, np.asarray(saved["frames"][t]), depth_of(saved, t), K,
                [{"track_id": int(k), "mesh": mesh[k], "diameter_m": diameter[k], "pose_4x4": in_cam[k]} for k in shown])
            for k, result in zip(shown, results):
                in_cam[k] = np.asarray(result["pose_4x4"], np.float64)
                rolled[k]["poses"][t] = to_world(saved, t, in_cam[k])
                rolled[k]["looked"][t] = bool(saved["seen"][t, k])
            seconds += time.time() - start
            object_frames += len(shown)
        print(f"tracked {object_frames} object-frames at {seconds / max(object_frames, 1):.3f} s each", flush=True)
        return rolled
    return track_clip


if __name__ == "__main__":
    main(tracker)
