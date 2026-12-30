# One photo of each MOVi clip, the one that shows the most things large, as the same lesson as the scans on a plain floor: python -m genpoint3d.inputs.movi_things <folder> <first clip> <how many> <workers>
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from genpoint3d.inputs.scanned_things import LIST, placed_as, scan, skins

MOVI, MOTION = Path.home() / "scratch/cache/movi_f384", Path.home() / "scratch/cache/movi_motion"
SIDE, PATCHES, CLEAR_PIXELS, FLOOR, ON_FLOOR = 384, 24, 3600, (60, 60, 1), 0.02
PART = {name: part for part, kinds in LIST.items() for groups in kinds.values() for alike in groups for name in alike}


def photo(clip, folder):
    camera, meshes, poses, world = np.load(MOVI / f"{clip}.camera.npz"), np.load(MOVI / f"{clip}.meshes.npz"), np.load(MOVI / f"{clip}.poses.npy"), np.load(MOTION / f"{clip}.npz")
    names, sizes = [str(name) for name in meshes["asset"]], meshes["scale"]
    assert (world["asset"] == meshes["asset"]).all()
    labels = np.load(MOVI / f"{clip}.labels384.npy")
    frame = int(np.argmax([(np.bincount(one.ravel(), minlength=len(names) + 1)[1:] > CLEAR_PIXELS).sum() for one in labels]))
    labels, depths = labels[frame], np.load(MOVI / f"{clip}.depth384.npy", mmap_mode="r")[frame]
    lens, seat = camera["intrinsics"][frame, 0, 0] * SIDE / camera["hw"][1], camera["extrinsics"][frame].astype(float)
    turns = seat[:3, :3] @ poses[:, frame, :3, :3] @ meshes["turn"]
    shifts = poses[:, frame, :3, 3] @ seat[:3, :3].T + seat[:3, 3]
    placed = [(scan(name)[0] * size @ turn.T + turn @ scan(name)[4] * size + shift, scan(name)[3]) for name, size, turn, shift in zip(names, sizes, turns, shifts)]
    middles = shifts + np.array([turn @ scan(name)[4] * size for name, size, turn in zip(names, sizes, turns)])

    from_world = turns[0] @ world["poses"][0, frame, :3, :3].T
    up, ground = from_world[:, 2], shifts[0] - from_world @ world["poses"][0, frame, :3, 3]
    ways = np.stack([*(np.stack(np.meshgrid(*[np.arange(SIDE) + 0.5 - SIDE / 2] * 2)) / lens), np.ones((SIDE, SIDE))], -1)
    on_floor = abs((ways * depths[..., None] - ground) @ up) < ON_FLOOR * depths
    labels = np.where(labels > 0, labels + 1, on_floor).astype(np.uint8)
    aside, patch = np.linalg.svd(up[None])[2][1], slice(SIDE // PATCHES // 2, None, SIDE // PATCHES)
    scene = dict(kinds=np.full(len(names) + 1, -1), knobs=np.array([[*FLOOR, 1, 0, 1, 0, 0]] + [[*np.ptp(scan(name)[0], 0) * size, 0, 0, 1, 0, 0] for name, size in zip(names, sizes)]),
                 turns=np.stack([np.stack([aside, np.cross(up, aside), up], -1), *turns]), shifts=np.stack([ground - FLOOR[2] / 2 * up, *middles]),
                 group=np.arange(len(names) + 1), seen=np.bincount(labels.ravel(), minlength=len(names) + 2)[None, 1:], intrinsics=np.array([[[lens, 0, SIDE / 2], [0, lens, SIDE / 2], [0, 0, 1]]]), extrinsics=np.eye(4)[None], hw=np.array([SIDE, SIDE]),
                 depths=depths[None, patch, patch], labels=labels[None, patch, patch], frame=frame, part=np.array([PART.get(name, "kubric_val") for name in names]), **placed_as(names, turns, middles, sizes))
    cv2.imwrite(str(folder / f"{clip}.png"), np.load(MOVI / f"{clip}.npy", mmap_mode="r")[frame][..., ::-1])
    np.savez_compressed(folder / f"{clip}.pixels.npz", labels=labels[None], depths=depths[None])
    np.savez(folder / f"{clip}.surface.npz", **skins(placed, lens, SIDE))
    np.savez(folder / f"{clip}.scene.npz", **scene)


if __name__ == "__main__":
    folder, (first, count, workers), began = Path(sys.argv[1]), map(int, sys.argv[2:]), time.time()
    clips = sorted(path.name[:7] for path in MOVI.glob("f*.camera.npz"))[first:first + count]
    folder.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        pool.starmap(photo, [(clip, folder) for clip in clips], 4)
    print(f"{len(clips)} photos in {time.time() - began:.0f}s", flush=True)
