import numpy as np
import torch

from genpoint3d.model.tracker.data import cell_xyz, image_projection, source


def clip(name):
    path, frames = source(name)
    saved = torch.load(path, weights_only=False)
    rgb = torch.from_numpy(np.load(frames / f"{name}.npy")).permute(0, 3, 1, 2)
    depth = torch.from_numpy(np.load(frames / f"{name}.depth.npy")).float()
    labels = torch.from_numpy(np.load(frames / f"{name}.labels.npy")).long()
    poses = torch.from_numpy(np.load(frames / f"{name}.poses.npy")).float()
    E = saved["extrinsics"].float()
    world = cell_xyz(depth, image_projection(saved["intrinsics"].float(), E, saved["hw"], 1.0)).permute(0, 2, 3, 1)
    return {"name": name, "rgb": rgb, "labels": labels, "poses": poses, "E": E, "world": world,
            "later": points_later(world[0], labels[0], poses, E[0])}


def points_later(first, labels, poses, camera):
    moves = torch.cat([torch.eye(4).expand(1, poses.shape[1], 4, 4), poses @ torch.linalg.inv(poses[:, :1])])
    moved = torch.einsum("thwij,hwj->thwi", moves[labels].permute(2, 0, 1, 3, 4), torch.cat([first, torch.ones_like(first[..., :1])], -1))
    return torch.einsum("ij,thwj->thwi", camera[:3], moved)
