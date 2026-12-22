"""Step 3.1: the two cubes 3D-Fixer's structure stage works in."""

import numpy as np

from genpoint3d.external.fixer.Cube import Cube

COARSE_OVER_POINTS = 2.0
GRID = 64


class EmptyShape(Exception):
    pass


def coarse_cube(points):
    low, high = points.min(0).astype(np.float64), points.max(0).astype(np.float64)
    return Cube((low + high) / 2, float((high - low).max() * COARSE_OVER_POINTS + 1e-6))


def fine_cube(coarse, occupancy):
    index = np.argwhere(occupancy)
    if not len(index):
        raise EmptyShape
    centres = (index + 0.5) / GRID - 0.5
    low, high = centres.min(0), centres.max(0)
    return Cube(coarse.in_body((low + high) / 2), float(coarse.side * ((high - low).max() + 1e-6)))
