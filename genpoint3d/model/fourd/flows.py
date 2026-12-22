# Pi4's track head: the measured flow from every frame to every other frame, and the motion features and the fine look map it matches, all from one pass
import argparse
import time
from functools import cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pi4 import Pi4
from pi4.models.layers import feature_pyramid, patch_positions

from genpoint3d.model.fourd.finder import OUT
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips, pi4_size


@torch.inference_mode()
def pi4_motion(model, images):
    B, T, _, H, W = images.shape
    mean = images.new_tensor((0.485, 0.456, 0.406)).reshape(1, 1, 3, 1, 1)
    deviation = images.new_tensor((0.229, 0.224, 0.225)).reshape(1, 1, 3, 1, 1)
    normalized = (images - mean) / deviation
    positions = patch_positions(B * T, H // 16, W // 16, images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, initial = model.geometry_decoder(model.encoder(normalized.flatten(0, 1)), positions, B, T)
        return model.motion_decoder(initial, tokens, positions, B, T)[:, 5:]


@torch.inference_mode()
def pi4_flows(model, images, query_frames, motion=None):
    T = images.shape[1]
    motion = pi4_motion(model, images) if motion is None else motion
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = tracker_features(model.tracker, motion, images[0])
    for t in query_frames:
        order = (torch.arange(T) + t) % T
        restore = order.argsort()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tracks, visibility, _ = model.tracker.head(features[None, order])
        yield t, tracks[:, restore], visibility[:, restore].sigmoid()


def tracker_features(tracker, motion, frames):
    H, W = frames.shape[-2:]
    pyramid = torch.cat([tracker.motion_features(feature_pyramid(tracker.proj(m.float()), H, W, 4))[0] for m in motion.split(1)])
    rgb = tracker.rgb_encoder(frames)
    return torch.cat([tracker.head.fmap_conv(x) for x in torch.cat((pyramid.to(rgb.dtype), rgb), dim=1).split(1)])


def pi4_input(frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    return torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()


def motion_saved(motion, images):
    T, _, H, W = images.shape[1:]
    return motion.float().reshape(T, H // 16, W // 16, -1).half().cpu().numpy()


def measured_flows(model, images, motion):
    T = images.shape[1]
    flows = {}
    for a, tracks_2d, visibility in pi4_flows(model, images, list(range(T)), motion):
        dense = tracks_2d[0].float().cpu().numpy()
        seen = visibility[0].float().cpu().numpy()
        for t in (t for t in range(T) if t != a):
            flows[f"{a}_{t}"] = np.stack([dense[t, ..., 0], dense[t, ..., 1], seen[t]]).astype(np.float16)
    return flows


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def saved_pi4(model_of, frames_of, folder, name, max_size):
    flows_path = folder / f"{name}.flows{max_size}all.npz"
    motion_path = folder / f"{name}.pi4motion{max_size}.npy"
    looks_path = folder / f"{name}.looks{OUT}.npy"
    if flows_path.exists() and motion_path.exists() and looks_path.exists():
        return False
    model = model_of()
    images = pi4_input(frames_of(), max_size)
    with torch.inference_mode():
        motion = pi4_motion(model, images)
        if not looks_path.exists():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                looks = tracker_features(model.tracker, motion, images[0])
            written(looks_path, lambda f: np.save(f, F.adaptive_avg_pool2d(looks.float(), OUT).half().cpu().numpy()))
        if not flows_path.exists():
            flows = measured_flows(model, images, motion)
            written(flows_path, lambda f: np.savez(f, **flows))
    if not motion_path.exists():
        written(motion_path, lambda f: np.save(f, motion_saved(motion, images)))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-size", type=int, default=384)
    p.add_argument("--val", type=int, default=0, help="the first this many Kubric val clips instead of the MOVi train clips")
    args = p.parse_args()
    model_of = cache(lambda: Pi4.from_pretrained("yyfz233/Pi4").cuda())
    folder, names = (KUBRIC_VAL, [f"{i:06d}" for i in range(args.val)]) if args.val else (MOVI, movi_clips())
    for name in names:
        start = time.time()
        if saved_pi4(model_of, lambda: np.load(folder / f"{name}.npy"), folder, name, args.max_size):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
