"""Training data: an object's true surface points, and its texture."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from genpoint3d.data.kubric_models import FINE, fetch, shape

SURFACE_POINTS = 2048


@lru_cache(maxsize=64)
def true_mesh(asset, size, gso):
    corners, walls = shape(asset, Path(gso), size, FINE)
    return trimesh.Trimesh(corners, np.array(walls), process=False)


def longest_side(asset, gso):
    corners = [[float(x) for x in line.split()[1:4]] for line in (fetch(asset, Path(gso)) / FINE).read_text().splitlines() if line.startswith("v ")]
    return float(np.ptp(np.array(corners), 0).max())


def texture(asset, gso):
    at = fetch(asset, Path(gso))
    uv, corners = [], []
    for line in (at / FINE).read_text().splitlines():
        part = line.split()
        if part[:1] == ["vt"]:
            uv.append([float(x) for x in part[1:3]])
        elif part[:1] == ["f"]:
            i = [int(x.split("/")[1]) - 1 for x in part[1:]]
            corners += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    return np.array(uv)[np.array(corners)], np.asarray(Image.open(at / "texture.png").convert("RGB"))


def surface_points(asset, size, gso, seed):
    return trimesh.sample.sample_surface(true_mesh(asset, size, str(gso)), SURFACE_POINTS, seed=seed)

