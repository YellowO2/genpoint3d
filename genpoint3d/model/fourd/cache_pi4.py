import argparse
from pathlib import Path

import numpy as np
import torch
from pi4 import Pi4

from genpoint3d.model.fourd.data import clip

CELL = 4


def first_camera(points, poses, scale):
    R, t = poses[0, :3, :3], poses[0, :3, 3]
    return torch.einsum("ji,...j->...i", R, points / scale - t) * scale


def pi4_outputs(model, name):
    c = clip(name)
    out = model(c["rgb"].float().div(255)[None].cuda(), query_frame=0)
    cells = lambda x: x[0, :, ::CELL, ::CELL].float().cpu()
    return {"tracks": first_camera(cells(out["tracks_3d"]), out["camera_poses"][0].float().cpu(), out["metric_scale"][0].float().cpu()),
            "visibility": cells(out["visibility"]), "track_confidence": cells(out["tracking_confidence"]),
            "dynamic": cells(out["dynamic_mask"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = Pi4.from_pretrained().cuda()
    for name in args.clips:
        np.savez(args.out / f"{name}.npz", **{k: v.numpy() for k, v in pi4_outputs(model, name).items()})
        print(name, flush=True)


if __name__ == "__main__":
    main()
