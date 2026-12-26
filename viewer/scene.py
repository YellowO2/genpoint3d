# our model's output, saved for view.py: every second pixel of every frame, at the model's depth, carried by its group's move into each frame; beside it the same pixels at their true depth carried by their true moves (runs on omen, in fyp, from the repo's folder)
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from genpoint3d.model.pixel_groups import PixelGroups, carried, truly_carried, with_truth
from genpoint3d.model.pi4_layers import Pi4Extended
from genpoint3d.model.matches import Matches
from save import FARTHEST, save

STEP = 2
CHUNK = 5000


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True); p.add_argument("--model", type=Path, required=True); p.add_argument("--true", nargs="*", default=["cameras"]); p.add_argument("--out", type=Path, default=Path.home() / "outputs/show")
    args = p.parse_args()
    brain = Pi4Extended().cuda().eval()
    b = with_truth(brain, Matches().cuda().eval(), args.clip)
    model = PixelGroups(brain, args.true).cuda().eval()
    model.load_state_dict({k: v for k, v in torch.load(args.model, map_location="cuda").items() if not k.startswith(("moves.", "position.gate."))})
    said = model(b)
    frames = len(b["depth"])
    grid = torch.zeros_like(b["depth"], dtype=torch.bool)
    grid[:, ::STEP, ::STEP] = True
    some = (grid & (b["depth"] > 0) & (b["depth"] < FARTHEST)).nonzero(as_tuple=True)
    ours = torch.cat([carried(said, part)[torch.arange(len(part[0]), device="cuda"), :, said["names"][part]] for part in zip(*[one.split(CHUNK) for one in some])])
    truly, _, known = truly_carried(b, some)
    pictures = ((b["picture"].permute(0, 2, 3, 1) + 1) * 127.5).byte()
    colours = pictures[some].cpu().numpy()
    sure = said["sure"][some].cpu().numpy()
    corner, next_one = b["true_rays"][0, :, 0, 0].tolist(), b["true_rays"][0, :, 1, 1].tolist()
    fx, fy = [1 / (far - near) for near, far in zip(corner, next_one)]
    K = np.array([[fx, 0, 0.5 - corner[0] * fx], [0, fy, 0.5 - corner[1] * fy], [0, 0, 1]])
    stood = F.pad(said["cameras"], (0, 0, 0, 1)).cpu().numpy()
    stood[:, 3, 3] = 1
    pictures = pictures.cpu().numpy()
    save(args.out / args.clip / f"ours_{args.model.parent.name}.npz", [ours[:, t].cpu().numpy() for t in range(frames)], [colours] * frames, stood, K, pictures, sure=[sure] * frames)
    save(args.out / args.clip / "truth.npz", [truly[known[:, t], t].cpu().numpy() for t in range(frames)], [colours[known[:, t].cpu().numpy()] for t in range(frames)], stood, K, pictures)
    print(f"{args.clip}: {len(some[0])} pixels, {int(said['names'].max()) + 1} groups")


if __name__ == "__main__":
    main()
