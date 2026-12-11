"""Step 3 data: the cells of a body's cube that camera rays cross."""

import cv2
import numpy as np

from genpoint3d.shape.EmptyCells import RESOLUTION, EmptyCells
from genpoint3d.shape.tools.cubes import coarse_cube


def carve(scene, seen, points):
    cube = coarse_cube(points)
    axis = (np.arange(RESOLUTION) + 0.5) / RESOLUTION - 0.5
    centres = cube.in_body(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)).astype(np.float32)
    empty = np.zeros(len(centres), bool)
    K = scene.intrinsics
    H, W = scene.depth.shape[1:]
    reach = cube.side / RESOLUTION * np.sqrt(3) / 2
    for t in range(len(scene.depth)):
        turn = scene.world_to_cam[t][:3, :3] @ scene.turns[seen.index, t]
        place = scene.world_to_cam[t][:3, :3] @ scene.places[seen.index, t] + scene.world_to_cam[t][:3, 3]
        cam = centres @ turn.T.astype(np.float32) + place.astype(np.float32)
        z = cam[:, 2]
        ahead = z > reach
        u = np.floor(cam[ahead, 0] / z[ahead] * K[0, 0] + K[0, 2]).astype(np.int64)
        v = np.floor(cam[ahead, 1] / z[ahead] * K[1, 1] + K[1, 2]).astype(np.int64)
        shown = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not shown.any():
            continue
        radius = int(np.ceil(reach * K[0, 0] / z[ahead][shown].min()))
        nearest = cv2.erode(scene.depth[t].astype(np.float32), np.ones((2 * radius + 1,) * 2, np.uint8))
        which = np.nonzero(ahead)[0][shown]
        empty[which] |= z[which] + reach < nearest[v[shown], u[shown]]
    return EmptyCells(empty.reshape((RESOLUTION,) * 3), cube)
