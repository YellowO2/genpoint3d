# Pi4's track head: the measured flow from every frame to every other frame, and the fine feature map it matches (--looks)
import argparse
import time
from functools import cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pi4 import Pi4

from genpoint3d.external.pi4.score_on_harness import pi4_flows, pi4_motion, tracker_features
from genpoint3d.model.fourd.finder import OUT
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips, pi4_size


def pi4_input(frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    return torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()


def motion_saved(motion, images):
    T, _, H, W = images.shape[1:]
    return motion.float().reshape(T, H // 16, W // 16, -1).half().cpu().numpy()


def measured_flows(model, frames, query_frames, max_size):
    T = len(frames)
    images = pi4_input(frames, max_size)
    motion = pi4_motion(model, images)
    flows = {}
    for a, tracks_2d, visibility in pi4_flows(model, images, sorted(set(query_frames)), motion):
        dense = tracks_2d[0].float().cpu().numpy()
        seen = visibility[0].float().cpu().numpy()
        for t in (t for t in range(T) if t != a):
            flows[f"{a}_{t}"] = np.stack([dense[t, ..., 0], dense[t, ..., 1], seen[t]]).astype(np.float16)
    return flows, motion_saved(motion, images)


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def saved_pi4(model_of, frames_of, folder, name, max_size):
    flows_path = folder / f"{name}.flows{max_size}all.npz"
    motion_path = folder / f"{name}.pi4motion{max_size}.npy"
    if flows_path.exists() and motion_path.exists():
        return False
    frames = frames_of()
    if flows_path.exists():
        images = pi4_input(frames, max_size)
        with torch.inference_mode():
            motion = motion_saved(pi4_motion(model_of(), images), images)
    else:
        flows, motion = measured_flows(model_of(), frames, range(len(frames)), max_size)
        written(flows_path, lambda f: np.savez(f, **flows))
    written(motion_path, lambda f: np.save(f, motion))
    return True


def saved_looks(model_of, frames_of, folder, name, max_size):
    path = folder / f"{name}.looks{OUT}.npy"
    if path.exists():
        return False
    images = pi4_input(frames_of(), max_size)
    with torch.inference_mode():
        motion = pi4_motion(model_of(), images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            looks = tracker_features(model_of().tracker, motion, images[0])
    written(path, lambda f: np.save(f, F.adaptive_avg_pool2d(looks.float(), OUT).half().cpu().numpy()))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-size", type=int, default=384)
    p.add_argument("--val", action="store_true")
    p.add_argument("--looks", action="store_true")
    args = p.parse_args()
    model_of = cache(lambda: Pi4.from_pretrained("yyfz233/Pi4").cuda())
    folder, names = (KUBRIC_VAL, [f"{i:06d}" for i in range(10)]) if args.val else (MOVI, movi_clips())
    for name in names:
        start = time.time()
        if (saved_looks if args.looks else saved_pi4)(model_of, lambda: np.load(folder / f"{name}.npy"), folder, name, args.max_size):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
