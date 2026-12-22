"""Step 3 data: the cells of a body's cube that camera rays cross."""

import numpy as np

from genpoint3d.external.fixer.EmptyCells import RESOLUTION, EmptyCells
from genpoint3d.external.fixer.FrameEmpty import FrameEmpty
from genpoint3d.external.fixer.tools.cubes import coarse_cube


def carve(scene, seen, points):
    cube = coarse_cube(points)
    axis = (np.arange(RESOLUTION) + 0.5) / RESOLUTION - 0.5
    centres = cube.in_body(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)).astype(np.float32)
    reach = cube.side / RESOLUTION * np.sqrt(3) / 2
    empty = np.zeros(len(centres), bool)
    for t in range(len(scene.depth)):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = scene.turns[seen.index, t], scene.places[seen.index, t]
        empty |= FrameEmpty(scene.depth[t], scene.intrinsics, scene.world_to_cam[t] @ pose, reach).at(centres)
    return EmptyCells(empty.reshape((RESOLUTION,) * 3), cube)
