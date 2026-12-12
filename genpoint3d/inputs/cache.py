"""Step 1, generate data: harness clips as the caches the network reads, DINOv3 features beside the frames and their depth."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from genpoint3d.week14.CachedClip import CachedClip
from genpoint3d.data.clips import is_tapvid3d, load, split
from genpoint3d.evaluate.score import to_first_camera, transform
from genpoint3d.week14.prepare.ModelInputs import ModelInputs
from genpoint3d.week14.prepare.VisualEncoder import VisualEncoder
from genpoint3d.week14.prepare.describe_clip import describe_clip
from genpoint3d.week14.prepare.encode_clip import encode_clip
from genpoint3d.week14.prepare.unproject_depths import unproject_depths
from genpoint3d.week14.tools.cell_depth import cell_depth
from genpoint3d.week14.train.data.ClipDataset import DEPTH

RES = 384
UPRIGHT = 0.7
KUBRIC_UP = np.array([0.0, 0.0, 1.0])


def world_up(world_to_cam):
    image_down = np.linalg.inv(world_to_cam)[:, :3, 1].mean(0)
    image_down /= np.linalg.norm(image_down)
    axis = np.abs(image_down).argmax()
    if abs(image_down[axis]) < UPRIGHT:
        raise ValueError(f"the camera's image-down axis averages {image_down} in the world, not near a world axis")
    up = np.zeros(3)
    up[axis] = -np.sign(image_down[axis])
    return up


def bodies(path, clip, truth):
    d = np.load(Path(path) / f"{clip.name}.npy", allow_pickle=True).item()
    world = d["centre_3d"][truth.points].transpose(1, 0, 2)[: clip.length].astype(np.float64)
    centre = np.full((clip.length, len(truth.points), 3), np.nan)
    centre[: len(world)] = transform(world, truth.world_to_cam[0])
    return torch.from_numpy(truth.segment[truth.points]).long(), torch.from_numpy(centre).float()


def model_inputs(path, clip, truth):
    w2c = truth.world_to_cam
    up = world_up(w2c) if is_tapvid3d(path) else KUBRIC_UP
    segment, centre = (None, None) if truth.segment is None else bodies(path, clip, truth)
    T = clip.length
    return ModelInputs(
        seq_id=clip.name, frames=torch.from_numpy(clip.frames), depths=torch.from_numpy(clip.depth).float(),
        intrinsics=torch.from_numpy(clip.intrinsics).float().expand(T, 3, 3).clone(),
        extrinsics=torch.from_numpy(w2c @ np.linalg.inv(w2c[0])).float(),
        traj=torch.from_numpy(to_first_camera(truth.tracks, w2c)).float(),
        visibility=torch.from_numpy(truth.visible), query_uv=torch.from_numpy(clip.query_xy).float(),
        query_t=torch.from_numpy(clip.query_t).long(), up=torch.from_numpy(w2c[0, :3, :3] @ up).float(), fps=clip.fps,
        segment=segment, centre=centre)


def main():
    p = argparse.ArgumentParser(fromfile_prefix_chars="@")
    p.add_argument("--clips", nargs="+", type=Path)
    p.add_argument("--data")
    p.add_argument("--split")
    p.add_argument("--setting", choices=("true", "estimated"), required=True)
    p.add_argument("--mode", choices=("tracking", "forecasting"), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--like", type=Path, required=True)
    args = p.parse_args()
    if bool(args.clips) == bool(args.split):
        raise SystemExit("give --clips or --split, one of them")
    paths = split(args.data, args.split) if args.split else args.clips
    args.cache.mkdir(parents=True, exist_ok=True)
    args.frames.mkdir(parents=True, exist_ok=True)
    like = CachedClip.from_dict(torch.load(args.like, weights_only=False))
    encoder = VisualEncoder(image_size=RES).to("cuda").eval()
    if encoder.dim != like.feat_dim:
        raise SystemExit(f"the encoder gives {encoder.dim}-wide features, {args.like} holds {like.feat_dim}")
    todo = [p for p in paths if not (args.cache / f"{Path(p).stem}.pt").exists()]
    print(f"{len(paths)} clips, {len(paths) - len(todo)} already cached, {len(todo)} to do", flush=True)
    for path in todo:
        clip, truth = load(path, args.setting, args.mode)
        inputs = model_inputs(path, clip, truth)
        cached = encode_clip(describe_clip(inputs), inputs, unproject_depths(inputs), encoder)
        small = np.stack([cv2.resize(f, (RES, RES), interpolation=cv2.INTER_AREA) for f in clip.frames])
        np.save(args.frames / f"{clip.name}.npy", small)
        np.save(args.frames / f"{clip.name}{DEPTH}", cell_depth(clip.depth, RES))
        torch.save(cached.to_dict(), args.cache / f"{clip.name}.pt")
        print(clip.name, clip.length, "frames,", len(clip.query_t), "points", flush=True)


if __name__ == "__main__":
    main()
