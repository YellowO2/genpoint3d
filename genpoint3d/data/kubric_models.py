import io
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

STORE = "https://storage.googleapis.com/kubric-public/assets/GSO/{}.tar.gz"
WHOLE = ".whole"
SHAPE = "collision_geometry.obj"
FINE = "visual_geometry.obj"


def fetch(name: str, home: Path, store: str = STORE) -> Path:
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


FLIP = np.diag([1.0, -1.0, -1.0])


def turns(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (q[..., k] for k in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def first_camera(o) -> tuple[np.ndarray, np.ndarray]:
    return turns(o["camera_quaternions"][0].astype(np.float64)), o["camera_positions"][0].astype(np.float64)


def to_first_camera(o, world: np.ndarray) -> np.ndarray:
    turn0, at0 = first_camera(o)
    return ((world - at0) @ turn0) @ FLIP


def poses(o) -> tuple[np.ndarray, np.ndarray]:
    turn = np.einsum("ij,otjk->otik", FLIP @ first_camera(o)[0].T, turns(o["quaternions"].astype(np.float64)))
    return turn, to_first_camera(o, o["positions"].astype(np.float64))
