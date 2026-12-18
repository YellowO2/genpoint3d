import numpy as np
import torch

from genpoint3d.model.tracker.data import SCRATCH, cell_xyz, image_projection, source

MOVI = SCRATCH / "cache" / "movi_f384"
KUBRIC_VAL = SCRATCH / "cache" / "kubric_frames384"
COLOURED = SCRATCH / "cache" / "gso_coloured"


def movi_clips():
    return sorted(f.name.removesuffix(".camera.npz") for f in MOVI.glob("*.camera.npz"))


def cameras(name):
    if (MOVI / f"{name}.camera.npz").exists():
        saved = np.load(MOVI / f"{name}.camera.npz")
        return MOVI, torch.from_numpy(saved["intrinsics"]), torch.from_numpy(saved["extrinsics"]), tuple(saved["hw"].tolist())
    path, frames = source(name)
    saved = torch.load(path, weights_only=False)
    return frames, saved["intrinsics"], saved["extrinsics"], saved["hw"]


def clip(name):
    frames, K, E, hw = cameras(name)
    rgb = torch.from_numpy(np.load(frames / f"{name}.npy")).permute(0, 3, 1, 2)
    depth = torch.from_numpy(np.load(frames / f"{name}.depth.npy")).float()
    labels = torch.from_numpy(np.load(frames / f"{name}.labels.npy")).long()
    poses = torch.from_numpy(np.load(frames / f"{name}.poses.npy")).float()
    E = E.float()
    world = cell_xyz(depth, image_projection(K.float(), E, hw, 1.0)).permute(0, 2, 3, 1)
    return {"name": name, "rgb": rgb, "labels": labels, "poses": poses, "E": E, "world": world,
            "later": points_later(world[0], labels[0], poses, E[0])}


def points_later(first, labels, poses, camera):
    moves = torch.cat([torch.eye(4).expand(1, poses.shape[1], 4, 4), poses @ torch.linalg.inv(poses[:, :1])])
    moved = torch.einsum("thwij,hwj->thwi", moves[labels].permute(2, 0, 1, 3, 4), torch.cat([first, torch.ones_like(first[..., :1])], -1))
    return torch.einsum("ij,thwj->thwi", camera[:3], moved)


def pi4_size(height, width, max_size):
    s = max_size / max(height, width)
    return max(16, round(width * s / 16) * 16), max(16, round(height * s / 16) * 16)


def padded(tracks, visible, length):
    extra = length - len(tracks)
    return (np.concatenate([tracks, np.repeat(tracks[-1:], extra, 0)]),
            np.concatenate([visible, np.zeros((extra, visible.shape[1]), bool)]))


class SavedFlows:
    def __init__(self, path):
        self.saved = np.load(path)

    def __getitem__(self, pair):
        v = self.saved[f"{pair[0]}_{pair[1]}"]
        return v[:2].transpose(1, 2, 0).astype(np.float32), v[2].astype(np.float32)
