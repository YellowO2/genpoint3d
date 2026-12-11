import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from genpoint3d.CachedClip import CachedClip
from genpoint3d.harness.clips import load, split
from genpoint3d.harness.score import to_first_camera
from genpoint3d.model import ADT_CACHE, ADT_FRAMES
from genpoint3d.prepare.ModelInputs import ModelInputs
from genpoint3d.prepare.VisualEncoder import VisualEncoder
from genpoint3d.prepare.describe_clip import describe_clip
from genpoint3d.prepare.encode_clip import encode_clip
from genpoint3d.prepare.unproject_depths import unproject_depths
from genpoint3d.tools.cell_depth import cell_depth
from genpoint3d.train.data.ClipDataset import DEPTH

RES = 384
UPRIGHT = 0.7


def world_up(world_to_cam):
    image_down = np.linalg.inv(world_to_cam)[:, :3, 1].mean(0)
    image_down /= np.linalg.norm(image_down)
    axis = np.abs(image_down).argmax()
    if abs(image_down[axis]) < UPRIGHT:
        raise ValueError(f"the camera's image-down axis averages {image_down} in the world, not near a world axis")
    up = np.zeros(3)
    up[axis] = -np.sign(image_down[axis])
    return up, image_down


def model_inputs(clip, truth):
    w2c = truth.world_to_cam
    up, image_down = world_up(w2c)
    T = clip.length
    inputs = ModelInputs(
        seq_id=clip.name, frames=torch.from_numpy(clip.frames), depths=torch.from_numpy(clip.depth).float(),
        intrinsics=torch.from_numpy(clip.intrinsics).float().expand(T, 3, 3).clone(),
        extrinsics=torch.from_numpy(w2c @ np.linalg.inv(w2c[0])).float(),
        traj=torch.from_numpy(to_first_camera(truth.tracks, w2c)).float(),
        visibility=torch.from_numpy(truth.visible), query_uv=torch.from_numpy(clip.query_xy).float(),
        query_t=torch.from_numpy(clip.query_t).long(), up=torch.from_numpy(w2c[0, :3, :3] @ up).float(), fps=clip.fps)
    return inputs, up, image_down


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--like", type=Path, required=True)
    args = p.parse_args()
    ADT_CACHE.mkdir(parents=True, exist_ok=True)
    ADT_FRAMES.mkdir(parents=True, exist_ok=True)
    like = CachedClip.from_dict(torch.load(args.like, weights_only=False))
    encoder = VisualEncoder(image_size=RES).to("cuda").eval()
    if encoder.dim != like.feat_dim:
        raise SystemExit(f"the encoder gives {encoder.dim}-wide features, {args.like} holds {like.feat_dim}")
    for path in split(args.data, "adt"):
        clip, truth = load(path, "estimated", "forecasting")
        inputs, up, image_down = model_inputs(clip, truth)
        cached = encode_clip(describe_clip(inputs), inputs, unproject_depths(inputs), encoder)
        torch.save(cached.to_dict(), ADT_CACHE / f"{clip.name}.pt")
        small = np.stack([cv2.resize(f, (RES, RES), interpolation=cv2.INTER_AREA) for f in clip.frames])
        np.save(ADT_FRAMES / f"{clip.name}.npy", small)
        np.save(ADT_FRAMES / f"{clip.name}{DEPTH}", cell_depth(clip.depth, RES))
        print(clip.name, clip.length, "frames,", len(clip.query_t), "queries, world up", up, "image down", image_down.round(2),
              flush=True)


if __name__ == "__main__":
    main()
