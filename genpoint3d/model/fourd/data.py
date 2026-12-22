from pathlib import Path

import numpy as np

SCRATCH = Path.home() / "scratch"
MOVI = SCRATCH / "cache" / "movi_f384"
KUBRIC_VAL = SCRATCH / "cache" / "kubric_frames384"
COLOURED = SCRATCH / "cache" / "gso_coloured"


def movi_clips():
    return sorted(f.name.removesuffix(".camera.npz") for f in MOVI.glob("*.camera.npz"))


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
