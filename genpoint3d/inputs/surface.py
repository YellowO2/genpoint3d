from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

from genpoint3d.data.kubric_models import FINE, fetch, shape

SURFACE_POINTS = 2048


@lru_cache(maxsize=64)
def true_mesh(asset, size, gso):
    corners, walls = shape(asset, Path(gso), size, FINE)
    return trimesh.Trimesh(corners, np.array(walls), process=False)


def longest_side(asset, gso):
    corners = [[float(x) for x in line.split()[1:4]] for line in (fetch(asset, Path(gso)) / FINE).read_text().splitlines() if line.startswith("v ")]
    return float(np.ptp(np.array(corners), 0).max())


def surface_points(asset, size, gso, seed):
    return trimesh.sample.sample_surface(true_mesh(asset, size, str(gso)), SURFACE_POINTS, seed=seed)

