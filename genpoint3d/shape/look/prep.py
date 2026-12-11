"""Step 3 look data: a Kubric clip's frames, true depth, masks and camera, and its bodies' true poses, for LookExamples."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from genpoint3d.shape.evaluate.four_anything.main import bodies_of


def prep(path, twins, out):
    clip, _, bodies, moving, seen = bodies_of(path, None, twins)
    T = len(bodies.pose)
    depth = clip.depth[:T].astype(np.float32)
    if np.isnan(depth).any() or bodies.seg.shape != depth.shape or bodies.segment.max() > 255:
        raise ValueError(f"{path.name}: depth has NaN, or masks {bodies.seg.shape} do not match depth {depth.shape}, or a mask id over 255")
    segment = bodies.segment[bodies.drawn]
    inside = np.array([[(binary_erosion(bodies.seg[t] == s) & np.isfinite(depth[t])).sum() for s in segment] for t in range(T)])
    folder = Path(out) / path.name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "frames.npy", clip.frames[:T])
    np.save(folder / "depth.npy", depth)
    np.save(folder / "seg.npy", bodies.seg.astype(np.uint8))
    np.savez(folder / "bodies.npz", intrinsics=clip.intrinsics, world_to_cam=clip.world_to_cam[:T], pose=bodies.pose, segment=segment,
             names=np.array(bodies.names), sizes=bodies.sizes, seen=seen, inside=inside,
             moving=np.isin(np.arange(len(segment)), moving), fps=clip.fps)
    print(f"{path.name}: {T} frames, {len(segment)} bodies, {len(moving)} moving, seen frames {seen.sum(0).tolist()}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--twins", required=True, help="folder of the clips' MOVi-F objects")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    for path in args.clips:
        prep(path, args.twins, args.out)


if __name__ == "__main__":
    main()
