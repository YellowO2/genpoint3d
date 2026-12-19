# decoder box, coarse: each filled cell of a cube drawn as a box, no TRELLIS decode; colours from the true mesh (stand-in for the colour each cell keeps)
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist

from genpoint3d.model.fourd.build import CUBES, GRID
from genpoint3d.model.fourd.data import COLOURED

CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
BOX_FACES = np.array([f for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)) for f in ((a, b, c), (a, c, d))])
BLOCKS = CUBES.parent / "gso_blocks"


def blocks(cube_path, asset):
    c = np.load(cube_path)
    rotation, scale = c["rotation"], float(c["scale"])
    centres = ((c["coords"].astype(np.float64) + 0.5) / GRID - 0.5) / scale @ rotation.T + c["center"]
    vertices = (centres[:, None] + CORNERS / (GRID * scale) @ rotation.T).reshape(-1, 3)
    faces = (BOX_FACES[None] + 8 * np.arange(len(centres))[:, None, None]).reshape(-1, 3)
    normals = np.tile(CORNERS / np.linalg.norm(CORNERS, axis=1, keepdims=True), (len(centres), 1)) @ rotation.T
    true = np.load(COLOURED / f"{asset}.npz")
    colours = np.repeat(true["colours"][cKDTree(true["vertices"]).query(centres)[1]], 8, 0)
    return dict(vertices=vertices, faces=faces.astype(np.int32), normals=normals, colours=colours, diameter=pdist(centres[ConvexHull(centres).vertices]).max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=BLOCKS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(CUBES.glob("*.npz")):
        np.savez(args.out / path.name, **blocks(path, path.stem))
    print(len(list(args.out.glob("*.npz"))), "block shapes in", args.out)


if __name__ == "__main__":
    main()
