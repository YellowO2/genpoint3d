import zlib
from pathlib import Path

import numpy as np

SCRATCH = Path.home() / "scratch"
MOVI = SCRATCH / "cache" / "movi_f384"
STREET = SCRATCH / "cache" / "street512"
STREET_MANY = SCRATCH / "cache" / "street_many"
STREET_SMALL = Path.home() / "data/realdrivesim/small"
STREET_TRUTH = Path.home() / "data/realdrivesim/truth"
KUBRIC_VAL = SCRATCH / "cache" / "kubric_frames384"
COLOURED = SCRATCH / "cache" / "gso_coloured"


def movi_clips():
    return sorted(f.name.removesuffix(".camera.npz") for f in MOVI.glob("*.camera.npz"))


def copied_from(size, full):
    return np.arange(size) * full // size + 0.5


def pi4_size(height, width, max_size):
    s = max_size / max(height, width)
    return max(16, round(width * s / 16) * 16), max(16, round(height * s / 16) * 16)


def held_out(asset):
    return zlib.crc32(asset.encode()) % 10 < 3
