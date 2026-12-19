"""Training data: an object's true surface points, with the colour its texture gives each point."""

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


def sampled(asset, size, gso, seed):
    mesh = true_mesh(asset, size, str(gso))
    points, faces = surface_points(asset, size, gso, seed)
    corner_uv, image = texture(asset, str(gso))
    if len(corner_uv) != len(mesh.faces):
        raise ValueError(f"{asset}: {len(corner_uv)} textured faces but {len(mesh.faces)} faces")
    weights = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], points)
    uv = np.einsum("nc,ncj->nj", weights, corner_uv[faces]) % 1.0
    h, w = image.shape[:2]
    rgb = image[np.round((1 - uv[:, 1]) * (h - 1)).astype(int), np.round(uv[:, 0] * (w - 1)).astype(int)]
    return points, rgb
