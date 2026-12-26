# a depth model's answer on a street clip, saved for view.py (runs on omen, each model in its own venv: true and pi4 in fyp, pi4_full and pi4_shown in pi4, depth_pro_2 in dp2, da3 in vipe, moge (MoGe-3) in fyp with ~/moge_extra (its Triton 3.7.1 and FlexGEMM) and ~/src/MoGe first on the path)
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from save import FARTHEST, save_depth

HOME = Path.home()
SMALL, TRUTH, OURS, DA3 = HOME / "data/realdrivesim/small", HOME / "data/realdrivesim/truth", HOME / "outputs/one_brain/two_streets", HOME / "kept"
SIZE = 256, 512
SEEN = 252, 504
SURE = 0.05
MEAN, DEVIATION = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def resized(pictures, size):
    return np.stack([cv2.resize(one, size[::-1], interpolation=cv2.INTER_AREA) for one in pictures])


def centred(focal, size):
    return np.array([[focal, 0, size[1] / 2], [0, focal, size[0] / 2], [0, 0, 1]])


def true(name, pictures):
    small = np.load(SMALL / f"{name}.npz")
    return np.load(TRUTH / f"{name}.npz")["depth"].astype(np.float64), small["K"] * [[pictures.shape[2] / small["hw"][1]], [pictures.shape[1] / small["hw"][0]], [1]]


def pi4(name, pictures):
    said = torch.load(OURS / f"{name}.pt", map_location="cpu")
    (left, across), (top, down) = said["lens"].tolist()
    return said["rest"].double().exp().numpy(), np.array([[1 / across, 0, 0.5 - left / across], [0, 1 / down, 0.5 - top / down], [0, 0, 1]])


# the published Pi4 whole: its depth after the sparse refiner; shown, as its own viewer shows it, without the pixels of low confidence or on depth and normal edges
def published_pi4(pictures, shown):
    from pi4 import Pi4
    from pi4.postprocess import geometry_confidence
    said = Pi4.from_pretrained().cuda()(torch.from_numpy(resized(pictures, SIZE)).permute(0, 3, 1, 2)[None].cuda().float() / 255)
    points, confidence = said["local_points"][0], said["confidence"][0]
    depth = points[..., 2]
    if shown:
        depth = torch.where(torch.stack([geometry_confidence(p, c) for p, c in zip(points, confidence)]) >= SURE, depth, torch.nan)
    across = (points[0, SIZE[0] // 2, :, 0] / points[0, SIZE[0] // 2, :, 2]).double().cpu().numpy()
    down = (points[0, :, SIZE[1] // 2, 1] / points[0, :, SIZE[1] // 2, 2]).double().cpu().numpy()
    (sx, x0), (sy, y0) = np.polyfit(np.arange(SIZE[1]) + 0.5, across, 1), np.polyfit(np.arange(SIZE[0]) + 0.5, down, 1)
    return depth.double().cpu().numpy(), np.array([[1 / sx, 0, -x0 / sx], [0, 1 / sy, -y0 / sy], [0, 0, 1]]), confidence.double().cpu().numpy()


def pi4_full(name, pictures):
    return published_pi4(pictures, False)


def pi4_shown(name, pictures):
    return published_pi4(pictures, True)


def depth_pro_2(name, pictures):
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms("depthpro2-h")
    said = model.infer(torch.stack([transform(one) for one in pictures]).to(next(model.parameters()).device))
    return said["depth"].double().cpu().numpy(), centred(float(said["focallength_px"]), pictures.shape[1:3])


def da3(name, pictures):
    sys.path[:0] = [str(HOME / "src/Depth-Anything-3/src")]; sys.path.append(str(DA3 / "da3_extra"))
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    model = create_object(OmegaConf.create(json.loads((DA3 / "da3_large/config.json").read_text())["config"])).eval()
    told = model.load_state_dict({k.removeprefix("model."): v for k, v in load_file(DA3 / "da3_large/model.safetensors").items()}, strict=False)
    assert not told.unexpected_keys and all("output_conv2_aux" in k for k in told.missing_keys), told
    said = model(torch.from_numpy((resized(pictures, SEEN) / np.float32(255) - MEAN) / DEVIATION).permute(0, 3, 1, 2)[None])
    return said.depth[0].double().numpy(), said.intrinsics[0].double().numpy().mean(0)


def moge(name, pictures, refine_steps=3):
    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained("microsoft/moge-3-vitl").cuda().eval()
    said = [model.infer(torch.from_numpy(one).permute(2, 0, 1).cuda().float() / 255, refine_steps=refine_steps) for one in pictures]
    depth = torch.stack([one["depth"] for one in said]).double().cpu().numpy()
    K = said[0]["intrinsics"].double().cpu().numpy() * [[pictures.shape[2]], [pictures.shape[1]], [1]]
    return depth, K


def moge_rough(name, pictures):
    return moge(name, pictures, 0)


@torch.no_grad()
def main():
    models = {one.__name__: one for one in (true, pi4, pi4_full, pi4_shown, depth_pro_2, da3, moge, moge_rough)}
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True); p.add_argument("--model", choices=models, required=True); p.add_argument("--out", type=Path, default=HOME / "outputs/show")
    p.add_argument("--sure", type=float, nargs="+", help="for a model that says its confidence: one file for each least confidence kept")
    args = p.parse_args()
    small = np.load(SMALL / f"{args.clip}.npz")
    pictures = np.stack([cv2.cvtColor(cv2.imdecode(small[f"rgb{t}"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for t in range(len(small["frames"]))])
    at_size = lambda depth: np.stack([cv2.resize(one, SIZE[::-1], interpolation=cv2.INTER_NEAREST) for one in depth])
    depth, K, *confidence = models[args.model](args.clip, pictures)
    K = K * [[SIZE[1] / depth.shape[2]], [SIZE[0] / depth.shape[1]], [1]]
    depth, real = at_size(depth), at_size(true(args.clip, pictures)[0])
    known = (real > 0) & (real < FARTHEST) & np.isfinite(depth)
    depth *= np.median(real[known] / depth[known])
    off = [np.median(np.abs(far[good] / near[good] - 1)) for far, near, good in zip(depth, real, known)]
    print(f"{args.model}: depth off by {np.mean(off):.3f}, lens {np.degrees(2 * np.arctan(SIZE[1] / 2 / K[0, 0])):.1f} degrees")
    cameras = small["world_to_camera"][0] @ np.linalg.inv(small["world_to_camera"])
    for least in args.sure or [None]:
        kept = depth if least is None else np.where(at_size(confidence[0]) >= least, depth, np.nan)
        named = args.model if least is None else f"{args.model}_sure_{least:g}"
        if least is not None:
            good = known & np.isfinite(kept)
            print(f"{named}: keeps {100 * good.sum() / known.sum():.0f}% of the pixels, depth off by {np.mean([np.median(np.abs(far[g] / near[g] - 1)) for far, near, g in zip(kept, real, good)]):.3f}")
        save_depth(args.out / args.clip / f"{named}.npz", kept, cameras, K, resized(pictures, SIZE))


if __name__ == "__main__":
    main()
