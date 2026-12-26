# our model's output, saved for view.py: every second pixel of every frame at the model's depth, as seen in its own frame (the shapes) and carried by its group's move into each frame; beside it the same pixels at their true depth carried by their true moves (runs on omen, in fyp, from the repo's folder)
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
    p.add_argument("--clip", required=True); p.add_argument("--model", type=Path, required=True); p.add_argument("--true", nargs="*", default=["cameras"]); p.add_argument("--out", type=Path, default=Path.home() / "outputs/show"); p.add_argument("--pixels-only", action="store_true", help="load only the pixel head and save only each frame's own points")
    args = p.parse_args()
    brain = Pi4Extended().cuda().eval()
    b = with_truth(brain, Matches().cuda().eval(), args.clip)
    model = PixelGroups(brain, args.true).cuda().eval()
    saved = {k: v for k, v in torch.load(args.model, map_location="cuda").items() if not k.startswith(("moves.", "position.gate."))}
    if args.pixels_only:
        saved = model.state_dict() | {k: v for k, v in saved.items() if k.startswith("pixels.")}
    model.load_state_dict(saved)
    said = model(b)
    frames = len(b["depth"])
    grid = torch.zeros_like(b["depth"], dtype=torch.bool)
    grid[:, ::STEP, ::STEP] = True
    some = (grid & (b["depth"] > 0) & (b["depth"] < FARTHEST)).nonzero(as_tuple=True)
    pictures = ((b["picture"].permute(0, 2, 3, 1) + 1) * 127.5).byte()
    colours, sure = pictures[some].cpu().numpy(), said["sure"][some].cpu().numpy()
    corner, next_one = b["true_rays"][0, :, 0, 0].tolist(), b["true_rays"][0, :, 1, 1].tolist()
    fx, fy = [1 / (far - near) for near, far in zip(corner, next_one)]
    K = np.array([[fx, 0, 0.5 - corner[0] * fx], [0, fy, 0.5 - corner[1] * fy], [0, 0, 1]])
    stood = F.pad(said["cameras"], (0, 0, 0, 1)).cpu().numpy()
    stood[:, 3, 3] = 1
    pictures = pictures.cpu().numpy()
    in_frame = [(some[0] == t).cpu().numpy() for t in range(frames)]
    own = said["points"][some].cpu().numpy()
    save(args.out / args.clip / f"seen_{args.model.parent.name}.npz", [own[one] for one in in_frame], [colours[one] for one in in_frame], stood, K, pictures, sure=[sure[one] for one in in_frame])
    if not args.pixels_only:
        ours = torch.cat([carried(said, said["points"][part], part)[torch.arange(len(part[0]), device="cuda"), :, said["names"][part]] for part in zip(*[one.split(CHUNK) for one in some])])
        truly, _, known = truly_carried(b, some)
        save(args.out / args.clip / f"ours_{args.model.parent.name}.npz", [ours[:, t].cpu().numpy() for t in range(frames)], [colours] * frames, stood, K, pictures, sure=[sure] * frames)
        save(args.out / args.clip / "truth.npz", [truly[known[:, t], t].cpu().numpy() for t in range(frames)], [colours[known[:, t].cpu().numpy()] for t in range(frames)], stood, K, pictures)
    print(f"{args.clip}: {len(some[0])} pixels, {int(said['names'].max()) + 1} groups")


if __name__ == "__main__":
    main()
