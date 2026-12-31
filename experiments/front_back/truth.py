import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import open3d
from genpoint3d.inputs.scanned_things import LIST, scan

HOME, SIDE = Path.home() / "scratch/cache", 384
OUT = HOME / "front_back"
PART = {name: part for part, kinds in LIST.items() for groups in kinds.values() for alike in groups for name in alike}


def files():
    scans = sorted((HOME / "scanned_floor_1000").glob("*.scene.npz"))
    movi = sorted((HOME / "movi_things_1100").glob("*.scene.npz"))
    train = [f for f in scans if "b9" not in f.name[:2]] + movi[:-100]
    return train, [f for f in scans if "b9" in f.name[:2]] + movi[-100:]


HELD = set(files()[1])


def layers(points, faces, rays):
    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.float32(points), np.uint32(faces))
    hits = scene.list_intersections(np.float32(np.concatenate([np.zeros_like(rays), rays], 1)))
    ends, far = hits["ray_splits"].numpy(), hits["t_hit"].numpy()
    has = ends[1:] > ends[:-1]
    front, back = np.full(len(rays), np.nan), np.full(len(rays), np.nan)
    if len(far):
        front[has] = np.minimum.reduceat(far, ends[:-1][has])
        back[has] = np.maximum.reduceat(far, ends[:-1][has])
    return front, back


def one(job):
    row, path = job
    s, pixels = np.load(path, allow_pickle=True), np.load(str(path).replace(".scene.", ".pixels."))
    labels, depth, lens = pixels["labels"][0], pixels["depths"][0], s["intrinsics"][0, 0, 0]
    across = (np.arange(SIDE) + .5 - SIDE / 2) / lens
    rays = np.stack([*np.meshgrid(across, across), np.ones((SIDE, SIDE))], -1)
    front, back, told = np.where(labels == 1, depth, np.nan), np.full(labels.shape, np.nan), np.where(labels == 1, 1, 0)
    info, off = [], []
    held = "b9" in path.name[:2] or path in HELD
    for k, (name, turn, shift, size) in enumerate(zip(s["assets"], s["thing_turns"], s["thing_shifts"], s["thing_sizes"])):
        mask = labels == k + 2
        if mask.sum() < 400 or (not held and PART.get(str(name)) != "taught"):
            continue
        points, _, _, faces, middle, _ = scan(str(name))
        a, b = layers((points + middle) * size @ turn.T + shift, faces, rays[mask])
        good = np.isfinite(a) & (abs(a / depth[mask] - 1) < .02)
        off.append(1 - good.mean())
        ys, xs = np.nonzero(mask)
        front[ys[good], xs[good]], back[ys[good], xs[good]], told[ys[good], xs[good]] = a[good], np.maximum(b, a)[good], k + 2
        info.append((row, k + 2, str(name), PART.get(str(name), "kubric_val"), size, float(np.median(depth[mask]))))
    return row, cv2.imread(str(path).replace(".scene.npz", ".png"))[..., ::-1], told, front, back, lens, info, off


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    train, test = files()
    every = (train + test)[:int(sys.argv[1])] if len(sys.argv) > 1 else train + test
    n = len(every)
    make = lambda name, kind, *shape: np.lib.format.open_memmap(OUT / f"{name}.npy", "w+", kind, (n, *shape))
    photo, told, front, back = make("photo", "u1", SIDE, SIDE, 3), make("told", "u1", SIDE, SIDE), make("front", "f4", SIDE, SIDE), make("back", "f4", SIDE, SIDE)
    lens, info, off = np.zeros(n), [], []
    cv2.setNumThreads(1)
    with Pool(8) as pool:
        for row, *x, l, i, o in pool.imap_unordered(one, enumerate(every), 4):
            photo[row], told[row], front[row], back[row] = x
            lens[row] = l
            info += i
            off += o
    np.savez(OUT / "info.npz", lens=lens, info=np.array(info, object), first_test=len(train), names=[f.name for f in every])
    print(n, "pictures", len(info), "things", len({i[2] for i in info}), "different; pixels off the picture's depth: middle", np.median(off), "worst tenth", np.quantile(off, .9), flush=True)
