# Find's instance map, saved for view.py: every pixel at its true depth, coloured by our map's group, by the true object, and red where our map gives it to a group made mostly of another thing (runs on omen, in fyp, from the repo's folder)
import argparse
from pathlib import Path

import numpy as np
import torch
from genpoint3d.model.one_shape import made_of, pictures, rays_through
from save import FARTHEST, save

RED, GREY = (220, 40, 40), (200, 200, 200)


def coloured(labels, seed):
    return np.random.default_rng(seed).integers(40, 230, (int(labels.max()) + 1, 3)).astype(np.uint8)[labels]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True); p.add_argument("--clips", type=Path, default=Path.home() / "outputs/one_brain/street_says"); p.add_argument("--out", type=Path, default=Path.home() / "outputs/show")
    args = p.parse_args()
    b = torch.load(args.clips / f"{args.clip}.light.pt", map_location="cuda")
    depth, labels, true_labels = b["depth"], b["labels"].long(), b["true_labels"].long()
    size = depth.shape[1:]
    rays = rays_through(*[one.cuda() for one in b["true_lens"]], size)
    near = (depth > 0) & (depth < FARTHEST)
    wrong = ~made_of({"depth": depth, "labels": labels, "true_labels": true_labels, "kinds": b["kinds"]})[labels, true_labels]
    stood = (b["true_cameras"][0] @ torch.linalg.inv(b["true_cameras"])).cpu().numpy()
    corner, next_one = rays[0, :, 0, 0].tolist(), rays[0, :, 1, 1].tolist()
    fx, fy = [1 / (far_one - near_one) for near_one, far_one in zip(corner, next_one)]
    K = np.array([[fx, 0, 0.5 - corner[0] * fx], [0, fy, 0.5 - corner[1] * fy], [0, 0, 1]])
    points = [((torch.cat([ray, torch.ones_like(ray[:1])]) * far).permute(1, 2, 0)[good].cpu().numpy() @ camera[:3, :3].T + camera[:3, 3]) for ray, far, good, camera in zip(rays, depth, near, stood)]
    near, labels, true_labels, wrong = [one.cpu().numpy() for one in (near, labels, true_labels, wrong)]
    seen = ((pictures(args.clip, len(depth), slice(None), size).permute(0, 2, 3, 1) + 1) * 127.5).byte().cpu().numpy()
    ours, truth = coloured(labels, 0), coloured(true_labels, 1)
    marked = np.where(wrong[..., None], np.array(RED, np.uint8), np.array(GREY, np.uint8))
    for name, colours in (("map_ours", ours), ("map_true", truth), ("map_wrong", marked)):
        save(args.out / args.clip / f"{name}.npz", points, [one[good] for one, good in zip(colours, near)], stood, K, colours)
    print(f"{args.clip}: {labels.max() + 1} groups of ours, {true_labels.max() + 1} true things, {100 * wrong[near].mean():.1f}% of pixels in a group made of another thing")


if __name__ == "__main__":
    main()
