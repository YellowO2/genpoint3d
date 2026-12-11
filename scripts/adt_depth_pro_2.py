import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from depth_pro_2 import create_model_and_transforms


def adt_clips(data):
    for clip_file in sorted((data / "adt" / "clips").glob("*.npz")):
        c = np.load(clip_file)
        fx, fy = c["fx_fy_cx_cy"][:2]
        if fx != fy:
            raise ValueError(f"{clip_file}: fx {fx} and fy {fy} differ, and Depth Pro 2 takes one focal")
        yield clip_file.stem, lambda c=c: [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy() for b in c["images_jpeg_bytes"]], float(fx)


def kubric_clips(root, names):
    from genpoint3d.harness.clips import kubric
    for name in names:
        clip = kubric(root / name)[0]
        fx, fy = clip.intrinsics[0, 0], clip.intrinsics[1, 1]
        if abs(fx - fy) > 1e-6 * fx:
            raise ValueError(f"{name}: fx {fx} and fy {fy} differ, and Depth Pro 2 takes one focal")
        yield name, lambda clip=clip: list(clip.frames), float(fx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, help="ADT: every clip of data/adt/clips, into data/adt/depth_pro_2")
    p.add_argument("--kubric", type=Path, help="Kubric: the clips --clips of this folder, into --out")
    p.add_argument("--clips", nargs="*", default=[])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (args.data is None) == (args.kubric is None):
        raise ValueError("give --data (ADT) or --kubric with --clips and --out")
    out = args.data / "adt" / "depth_pro_2" if args.data else args.out
    clips = adt_clips(args.data) if args.data else kubric_clips(args.kubric, args.clips)
    out.mkdir(parents=True, exist_ok=True)
    model, transform = create_model_and_transforms("depthpro2-h")
    for name, read_frames, fx in clips:
        dst = out / f"{name}.npy"
        if dst.exists():
            continue
        frames = read_frames()
        started = time.time()
        depth = torch.stack([q["depth"].float() for q in model.infer_video((transform(f) for f in frames), f_px=fx)])
        depth = depth.cpu().numpy()
        if depth.shape != (len(frames), *frames[0].shape[:2]) or np.isnan(depth).any() or (depth <= 0).any():
            raise ValueError(f"{name}: depth {depth.shape} for {len(frames)} frames of {frames[0].shape[:2]}, or NaN, or not above zero")
        np.save(dst, depth.astype(np.float32))
        print(name, depth.shape, float(np.median(depth)), f"infinitely far {np.isinf(depth).mean():.2%}", f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
