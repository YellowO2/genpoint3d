"""Step 3 data: a body's seen points, fused in its own frame."""

import numpy as np

DEDUPE_SHARE = 1 / 256


def fused_points(scene, seen):
    pieces = []
    for t in np.nonzero(seen.inside.any((1, 2)))[0]:
        v, u = np.nonzero(seen.inside[t])
        z = scene.depth[t, v, u].astype(np.float64)
        K = scene.intrinsics
        cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
        cam_to_world = np.linalg.inv(scene.world_to_cam[t])
        world = cam @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]
        pieces.append((world - scene.places[seen.index, t]) @ scene.turns[seen.index, t])
    points = np.concatenate(pieces)
    cell = (points.max(0) - points.min(0)).max() * DEDUPE_SHARE
    return (np.unique(np.round(points / cell), axis=0) * cell).astype(np.float32)
