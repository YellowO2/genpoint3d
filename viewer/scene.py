# our model's output, saved for view.py: its depth map, and every thing's sticker as the model makes it, carried by its moves; what no pixel of its own frame shows is painted orange (runs on omen, in fyp, from the repo's folder)
import argparse
from pathlib import Path

import numpy as np
import torch
from genpoint3d.model.one_shape import SHARPER, WIDER, before_its_camera, onward, prepared, settled
from genpoint3d.model.object_reader import Objects
from save import FARTHEST, save, save_depth

ORANGE = 235, 130, 40


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True); p.add_argument("--clips", type=Path, default=Path.home() / "scratch/merged_smoke/clips", help="what the brain said, as one_shape.py saves it"); p.add_argument("--stickers", type=Path, default=Path.home() / "outputs/one_brain/merged_by_heart_2/model.pt"); p.add_argument("--given", type=int, default=6); p.add_argument("--out", type=Path, default=Path.home() / "outputs/show")
    args = p.parse_args()
    model = Objects().cuda().eval()
    model.load_state_dict(torch.load(args.stickers, map_location="cuda"))
    b = prepared(args.clips, args.clip, args.given, model)
    s, (far, moves, centre, *_) = b["sheet"], model(b)
    moves, kept = settled(moves, centre, b["formatted"]["bodies"]), far.exp() < FARTHEST
    pictures = ((b["picture"].permute(0, 2, 3, 1) + 1) * 127.5).byte()
    height, width = pictures.shape[1:3]
    _, home, row, column = s["place"]
    in_picture = [((one - int(WIDER * SHARPER * n)) // SHARPER).clamp(0, n - 1) for one, n in ((row, height), (column, width))]
    colours = torch.where(s["first"][:, None], pictures[home, in_picture[0], in_picture[1]], torch.tensor(ORANGE, dtype=torch.uint8, device="cuda"))[kept].cpu().numpy()
    cameras = b["world_to_camera"]
    into = cameras[0] @ onward(moves, b) @ torch.linalg.inv(cameras[b["owner"]])[:, None]
    piece, places = s["piece"][kept], before_its_camera(far, kept, s)
    points = [(torch.einsum("nij,nj->ni", into[piece, t, :3, :3], places) + into[piece, t, :3, 3]).cpu().numpy() for t in range(args.given)]
    corner, next_one = b["rays"][0, :, 0, 0].tolist(), b["rays"][0, :, 1, 1].tolist()
    fx, fy = [1 / (far_one - near_one) for near_one, far_one in zip(corner, next_one)]
    K = np.array([[fx, 0, 0.5 - corner[0] * fx], [0, fy, 0.5 - corner[1] * fy], [0, 0, 1]])
    stood, pictures = (cameras[0] @ torch.linalg.inv(cameras)).cpu().numpy(), pictures.cpu().numpy()
    save(args.out / args.clip / "ours.npz", points, [colours] * args.given, stood, K, pictures)
    save_depth(args.out / args.clip / "our_depth.npz", b["rest"].double().exp().cpu().numpy(), stood, K, pictures)
    print(f"{args.clip}: {len(places)} points on {s['count']} stickers, {(~s['first'][kept]).float().mean():.0%} of them filled in")


if __name__ == "__main__":
    main()
