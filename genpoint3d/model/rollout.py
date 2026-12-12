"""The saved clip arrays a tracker reads (frames, depth, seg, bodies) and the tracks it writes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion


@lru_cache(maxsize=None)
def clip_arrays(folder):
    folder = Path(folder)
    return {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("frames", "depth", "seg")} | dict(np.load(folder / "bodies.npz"))


def seen_points(saved, k, t):
    K, depth = saved["intrinsics"], np.asarray(saved["depth"][t])
    shown = saved["seg"][t] == saved["segment"][k]
    v, u = np.nonzero(binary_erosion(shown) & np.isfinite(depth))
    z = depth[v, u].astype(np.float64)
    cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
    to_world = np.linalg.inv(saved["world_to_cam"][t])
    return cam @ to_world[:3, :3].T + to_world[:3, 3], shown


def save_rolled(rolled, file):
    out = {"found": np.array(sorted(rolled), int)}
    for k, body in rolled.items():
        out |= {f"pose{k}": body["poses"], f"good{k}": body["looked"]}
    np.savez(file, **out)
