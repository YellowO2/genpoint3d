from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from genpoint3d.data.clips import load
from genpoint3d.evaluate.score import STATIC_M
from genpoint3d.week14.network.ladder import MOVING_TURN_DEG, seen_bodies, turn_error_deg
from genpoint3d.model.shape.make.load_scene import load_scene
from genpoint3d.data.traj_scale import GRAVITY
from genpoint3d.week14.train.data import mujoco_clip
from genpoint3d.week14.train.tools.regress import _carried


def bodies_of(path, gso, twins):
    clip, truth = load(path, "true", "tracking")
    T = clip.length
    if (path / "manifest.json").exists():
        mj = mujoco_clip.load(path, gso)
        bodies = SimpleNamespace(seg=mj.seg[:T], segment=mj.segment, drawn=mj.drawn, pose=mj.pose[:T, mj.drawn], gravity=mj.gravity)
    else:
        scene = load_scene(path, Path(twins) / f"{path.name}.npz")
        scale = clip.frames.shape[1] // scene.segments.shape[1]
        n = len(scene.assets)
        pose = np.tile(np.eye(4), (T, n, 1, 1))
        pose[..., :3, :3], pose[..., :3, 3] = scene.turns[:, :T].swapaxes(0, 1), scene.places[:, :T].swapaxes(0, 1)
        bodies = SimpleNamespace(seg=scene.segments[:T].repeat(scale, 1).repeat(scale, 2), segment=np.arange(1, n + 1), drawn=np.arange(n),
                                 pose=pose, gravity=np.array([0.0, 0.0, -GRAVITY]), names=scene.assets, sizes=scene.sizes)
    moving = (np.linalg.norm(bodies.pose[:, :, :3, 3] - bodies.pose[:1, :, :3, 3], axis=-1).max(0) > STATIC_M) | \
             (turn_error_deg(bodies.pose[..., :3, :3], bodies.pose[:1, ..., :3, :3]).max(0) > MOVING_TURN_DEG)
    return clip, truth, bodies, np.flatnonzero(moving), seen_bodies(bodies, T)



def filled(pose, frames, T, fall):
    good = np.zeros(T, bool)
    good[frames] = True
    R, shift = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    R[frames], shift[frames] = pose[:, :3, :3], pose[:, :3, 3]
    t = lambda x: torch.from_numpy(x)[None, :, None]
    Rt, st, _ = _carried(t(R), t(shift), t(good), torch.zeros(1, 1, 3, dtype=torch.float64), torch.from_numpy(fall)[None],
                         torch.zeros(1, T, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    out = np.tile(np.eye(4), (T, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = Rt[0, :, 0].numpy(), st[0, :, 0].numpy()
    return out



def linked(pose, true, first):
    return pose @ np.linalg.inv(pose[first]) @ true[first]

