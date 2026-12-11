import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from genpoint3d.tools.kubric_models import FINE, SHAPE

SURFACE_POINTS = 4096
FLOOR_Z = 0.0


@dataclass(frozen=True)
class MujocoClip:
    name: str
    kind: str
    split: str
    fps: float
    floor_z: float
    gravity: np.ndarray
    seg: np.ndarray
    segment: np.ndarray
    pose: np.ndarray
    centre_speed: np.ndarray
    spin: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    centre_of_mass: np.ndarray
    friction: np.ndarray
    bounce: np.ndarray
    floor_friction: float
    floor_bounce: float
    surface: tuple
    hull: tuple

    @property
    def drawn(self):
        return np.flatnonzero(self.segment > 0)


@lru_cache(maxsize=None)
def surface_points(folder: Path) -> np.ndarray:
    mesh = trimesh.load(folder / FINE, force="mesh")
    return np.asarray(trimesh.sample.sample_surface_even(mesh, SURFACE_POINTS, seed=0)[0])


@lru_cache(maxsize=None)
def hull_corners(folder: Path) -> np.ndarray:
    corners = np.array([[float(x) for x in line.split()[1:4]] for line in (folder / SHAPE).read_text().splitlines()
                        if line.startswith("v ")])
    return corners[ConvexHull(corners).vertices]


def load(folder, gso) -> MujocoClip:
    folder, gso = Path(folder), Path(gso)
    manifest = json.loads((folder / "manifest.json").read_text())
    b = np.load(folder / "bodies.npz")
    seg = np.load(folder / "render.npz")["seg"]
    segment = b["render_segment"]
    shapes = [gso / str(n) if s > 0 else None for n, s in zip(b["names"], segment)]
    missing = [str(s) for s in shapes if s is not None and not (s / FINE).exists()]
    if missing:
        raise FileNotFoundError(f"{folder.name}: no shapes for {missing}")
    return MujocoClip(folder.name, manifest["kind"], manifest["split"], float(b["fps"]), FLOOR_Z,
                      b["gravity"], seg, segment, b["pose"], b["centre_speed"], b["spin"], b["mass"], b["inertia_about_centre"],
                      b["centre_of_mass"], b["friction"], b["bounce"], float(b["floor_friction"]), float(b["floor_bounce"]),
                      tuple(surface_points(s) if s else None for s in shapes), tuple(hull_corners(s) if s else None for s in shapes))
