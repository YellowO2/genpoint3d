"""Step 3 look data: one body in one frame, its true pose and speed played wrong by a drawn error, the inputs the look gets and what it should answer."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation
from threeDFixer.datasets.utils import voxelize_mesh
from torch.utils.data import Dataset

from genpoint3d.shape.Augment import Augment
from genpoint3d.shape.Body import FEATURE_SIZE, Body
from genpoint3d.shape.Cube import Cube
from genpoint3d.shape.EmptyCells import RESOLUTION
from genpoint3d.shape.FrameEmpty import FrameEmpty
from genpoint3d.shape.tools.cubes import GRID
from genpoint3d.shape.tools.stage_input import image_inputs, stage_input
from genpoint3d.tools.kubric_models import FINE

SMALL_MOVE_M, SMALL_TURN_DEG = 0.005, 3.0
LARGE_SHARE, LARGE_TURN_DEG = 0.3, (30.0, 180.0)
SPEED_NOISE, SPIN_NOISE = 0.1, 0.5
CUBE_MARGIN = 1e-3
ERRORS = ("mixed", "small", "large")


@lru_cache(maxsize=None)
def clip_arrays(folder):
    folder = Path(folder)
    return {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("frames", "depth", "seg")} | dict(np.load(folder / "bodies.npz"))


@lru_cache(maxsize=None)
def true_mesh(name, gso):
    mesh = trimesh.load(Path(gso) / name / FINE, force="mesh")
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)


def turn_about(rng, angle_deg):
    axis = rng.normal(size=3)
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(angle_deg)).as_matrix()


def look_items(folders):
    items = []
    for folder in folders:
        saved = clip_arrays(folder)
        for k in np.flatnonzero(saved["seen"].any(0)):
            first = int(np.flatnonzero(saved["seen"][:, k])[0])
            last_seen = first
            for t in range(first, len(saved["seen"])):
                if saved["inside"][t, k] > 0:
                    items.append((str(folder), int(k), t, first, t - last_seen))
                if saved["seen"][t, k]:
                    last_seen = t
    return items


def speed_and_spin(pose, fps, t):
    a, b = (t - 1, t) if t > 0 else (0, 1)
    return (pose[b, :3, 3] - pose[a, :3, 3]) * fps, Rotation.from_matrix(pose[b, :3, :3] @ pose[a, :3, :3].T).as_rotvec() * fps


class LookExamples(Dataset):
    def __init__(self, folders, gso, error, seed=None, find=None, find_share=0.0):
        self.items, self.gso, self.error, self.seed, self.find, self.find_share = look_items(folders), str(gso), error, seed, find, find_share

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else (self.seed, i))
        if self.find is not None and rng.random() < self.find_share:
            return self.found(rng)
        folder, k, t, first, unseen = self.items[i]
        saved = clip_arrays(folder)
        pose, K = saved["pose"][t, k], saved["intrinsics"]
        shown = saved["seg"][t] == saved["segment"][k]
        depth = np.asarray(saved["depth"][t])
        v, u = np.nonzero(binary_erosion(shown) & np.isfinite(depth))
        z = depth[v, u].astype(np.float64)
        cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
        to_body = np.linalg.inv(saved["world_to_cam"][t] @ pose)
        points = cam @ to_body[:3, :3].T + to_body[:3, 3]

        corners, walls = true_mesh(str(saved["names"][k]), self.gso)
        canonical = Rotation.from_quat(rng.normal(size=4)).as_matrix()
        turned = corners @ canonical.T
        low, high = turned.min(0), turned.max(0)
        cube = Cube(canonical.T @ ((low + high) / 2), float((high - low).max() * (1 + CUBE_MARGIN)))
        large = self.error == "large" or (self.error == "mixed" and rng.random() < LARGE_SHARE)
        turn = turn_about(rng, rng.uniform(*LARGE_TURN_DEG) if large else rng.normal(0, SMALL_TURN_DEG))
        move = rng.normal(0, SMALL_MOVE_M, 3)

        speed, spin = speed_and_spin(saved["pose"][:, k], float(saved["fps"]), t)
        played_turn = pose[:3, :3] @ canonical.T @ turn.T
        speed_noise, spin_noise = rng.normal(0, SPEED_NOISE, 3), rng.normal(0, SPIN_NOISE, 3)
        feature = np.zeros(FEATURE_SIZE, np.float32)
        feature[:8] = [1.0, *(played_turn.T @ speed + speed_noise), *(played_turn.T @ spin + spin_noise), unseen / float(saved["fps"])]

        reach = cube.side / RESOLUTION * np.sqrt(3) / 2
        body = Body(points, feature, FrameEmpty(depth, K, saved["world_to_cam"][t] @ pose, reach), np.asarray(saved["frames"][t]), shown)
        inputs = stage_input(body, cube, Augment(turn @ canonical, 1.0, move / cube.side))
        first_shown = saved["seg"][first] == saved["segment"][k]
        first_sight = image_inputs(Body(points, feature, None, np.asarray(saved["frames"][first]), first_shown))[0]
        target = voxelize_mesh(Augment(canonical, 1.0, np.zeros(3)).apply(cube.normalised(corners)), walls, clip_range_first=True, return_mask=False)
        return {"target": target.float(), "points": inputs.points, "mask": inputs.mask, "feature": inputs.feature, "instance": inputs.instance,
                "scene": inputs.scene, "first": first_sight, "look": torch.tensor(1.0), "turn": torch.from_numpy(turn).float(),
                "move": torch.from_numpy(move / cube.side * GRID).float(), "speed": torch.from_numpy(-speed_noise).float(),
                "spin": torch.from_numpy(-spin_noise).float(), "visible": torch.tensor(float(saved["seen"][t, k])), "side": torch.tensor(cube.side)}

    def found(self, rng):
        example = self.find[int(rng.integers(len(self.find)))]
        if "instance" not in example:
            raise ValueError("find examples need the body's frame: use the _view folders")
        zeros = torch.zeros(3)
        return example | {"first": example["instance"], "look": torch.tensor(0.0), "turn": torch.eye(3), "move": zeros, "speed": zeros, "spin": zeros,
                          "visible": torch.tensor(0.0), "side": torch.tensor(1.0)}
