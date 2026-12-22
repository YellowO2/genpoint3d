"""Step 3.2: marching cubes turns a grid into a mesh in the body's frame."""

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.measure import marching_cubes

from genpoint3d.external.fixer.tools.cubes import GRID, EmptyShape

SHELL_INSET = 0.5


def mesh(grid):
    if not grid.occupancy.any():
        raise EmptyShape
    filled = binary_fill_holes(grid.occupancy).astype(np.float32)
    vertices, faces, normals, _ = marching_cubes(np.pad(filled, 1), 0.5)
    vertices = vertices - SHELL_INSET * normals
    return grid.cube.in_body((vertices - 0.5) / GRID - 0.5), faces[:, ::-1].copy()
