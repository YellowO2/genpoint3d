from pathlib import Path

SCRATCH = Path.home() / "scratch"
MOVI = SCRATCH / "cache" / "movi_f384"
STREET = SCRATCH / "cache" / "street512"
STREET_MANY = SCRATCH / "cache" / "street_many"
STREET_SMALL = Path.home() / "data/realdrivesim/small"
KUBRIC_VAL = SCRATCH / "cache" / "kubric_frames384"


def movi_clips():
    return sorted(f.name.removesuffix(".camera.npz") for f in MOVI.glob("*.camera.npz"))


def pi4_size(height, width, max_size):
    s = max_size / max(height, width)
    return max(16, round(width * s / 16) * 16), max(16, round(height * s / 16) * 16)


def listed(names):
    return [n for name in names for n in (Path(name).read_text().split() if name.endswith(".txt") else [name])]
