# what our model made of a clip, saved for view.py: every thing from the frame it looks biggest in, the ones that move carried by their moves (runs on omen, in fyp, from the repo's folder)
import argparse
from pathlib import Path

import numpy as np
import torch
from genpoint3d.model.kept_once import points_in_world
from genpoint3d.model.one_shape import SHARPER, prepared
from save import FARTHEST, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True, help="what the brain said, as one_shape.py saves it"); p.add_argument("--clip", required=True); p.add_argument("--given", type=int, default=6); p.add_argument("--out", type=Path, default=Path.home() / "outputs/show")
    args = p.parse_args()
    b = prepared(args.clips, args.clip, args.given)
    depth, pictures = b["rest"].exp(), ((b["picture"].permute(0, 2, 3, 1) + 1) * 127.5).byte()
    pieces, frames = b["pieces"][:, 1::SHARPER, 1::SHARPER], torch.arange(args.given, device="cuda")
    mine = (pieces >= 0) & (b["owner"][pieces.clamp_min(0)] == frames[:, None, None]) & (depth < FARTHEST)
    came, things, moves = mine.nonzero()[:, 0], b["labels"][mine], b["fitted"].double()
    first, world = b["world_to_camera"][0].double(), points_in_world(depth, b["rays"], b["world_to_camera"])[mine].double()
    points = []
    for t in frames:
        carried = first @ moves[things, t] @ torch.linalg.inv(moves[things, came])
        points.append((torch.einsum("nij,nj->ni", carried[:, :3, :3], world) + carried[:, :3, 3]).cpu().numpy())
    corner, next_one = b["rays"][0, :, 0, 0].tolist(), b["rays"][0, :, 1, 1].tolist()
    fx, fy = [1 / (far - near) for near, far in zip(corner, next_one)]
    K = np.array([[fx, 0, 0.5 - corner[0] * fx], [0, fy, 0.5 - corner[1] * fy], [0, 0, 1]])
    cameras = (first @ torch.linalg.inv(b["world_to_camera"].double())).cpu().numpy()
    save(args.out / args.clip / "ours.npz", points, [pictures[mine].cpu().numpy()] * args.given, cameras, K, pictures.cpu().numpy())
    print(f"{args.clip}: {len(world)} points, {int((moves - torch.eye(4, device='cuda')).abs().amax((1, 2, 3)).gt(1e-4).sum())} things move")


if __name__ == "__main__":
    main()
