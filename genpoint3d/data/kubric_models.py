"""The 3D models Kubric's clips are made of (Google Scanned Objects), kept whole in one directory."""

import io
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

STORE = "https://storage.googleapis.com/kubric-public/assets/GSO/{}.tar.gz"
WHOLE = ".whole"                  # written once every file of a model is there
SHAPE = "collision_geometry.obj"  # the low-poly shape Kubric's physics engine used
FINE = "visual_geometry.obj"      # the fine one, the surface the video shows
def fetch(name: str, home: Path, store: str = STORE) -> Path:
    """The model's directory under `home`, fetched whole from Kubric's public store if not there."""
    at = home / name
    if not (at / WHOLE).exists():
        at.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(store.format(urllib.parse.quote(name))) as r, tarfile.open(fileobj=io.BytesIO(r.read())) as tar:
            for m in tar.getmembers():
                if m.isfile():
                    (at / Path(m.name).name).write_bytes(tar.extractfile(m).read())
        (at / WHOLE).touch()
    return at


def shape(name: str, home: Path, longest: float, file: str = SHAPE) -> tuple[np.ndarray, list]:
    """A model's corners (V, 3) in metres and its walls (F, 3), sized as Kubric sizes it: `longest` its longest side."""
    corners, walls = [], []
    for line in (fetch(name, home) / file).read_text().splitlines():
        part = line.split()
        if part[:1] == ["v"]:
            corners.append([float(x) for x in part[1:4]])
        elif part[:1] == ["f"]:
            i = [int(x.split("/")[0]) - 1 for x in part[1:]]
            walls += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    corners = np.array(corners)
    return corners * longest / (corners.max(0) - corners.min(0)).max(), walls


FLIP = np.diag([1.0, -1.0, -1.0])  # Blender's camera axes to OpenCV's


def turns(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions, w first -> (..., 3, 3) the turns they are."""
    w, x, y, z = (q[..., k] for k in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def first_camera(o) -> tuple[np.ndarray, np.ndarray]:
    return turns(o["camera_quaternions"][0].astype(np.float64)), o["camera_positions"][0].astype(np.float64)


def to_first_camera(o, world: np.ndarray) -> np.ndarray:
    turn0, at0 = first_camera(o)
    return ((world - at0) @ turn0) @ FLIP


def from_first_camera(o, seen: np.ndarray) -> np.ndarray:
    turn0, at0 = first_camera(o)
    return (seen @ FLIP) @ turn0.T + at0


def poses(o) -> tuple[np.ndarray, np.ndarray]:
    """Each of a clip's objects `o` in every frame, seen from the first frame's camera, in metres: its turn
    (O, T, 3, 3) and the place of its origin (O, T, 3), so a point on it at `x` in frame s is at
    turn[t] @ turn[s].T @ (x - place[s]) + place[t] in frame t."""
    turn = np.einsum("ij,otjk->otik", FLIP @ first_camera(o)[0].T, turns(o["quaternions"].astype(np.float64)))
    return turn, to_first_camera(o, o["positions"].astype(np.float64))


def floor(o, ground: np.ndarray) -> np.ndarray:
    """(4, 3) the floor as a game's flat body: the corners of the rectangle on Kubric's floor (z = 0) that holds
    `ground` (P, 3), the clip's floor points in metres seen from its first frame's camera, in that camera."""
    world = from_first_camera(o, ground.astype(np.float64))
    (x0, y0), (x1, y1) = world[:, :2].min(0), world[:, :2].max(0)
    return to_first_camera(o, np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]))
