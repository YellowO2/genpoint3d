# Pi4's track head: the measured flow from every frame to every other frame
import argparse
import time

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4

from genpoint3d.external.pi4.score_on_harness import pi4_flows, pi4_motion, pi4_size
from genpoint3d.model.fourd.data import MOVI, movi_clips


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


class SavedFlows:
    def __init__(self, path):
        self.saved = np.load(path)

    def __getitem__(self, pair):
        v = self.saved[f"{pair[0]}_{pair[1]}"]
        return v[:2].transpose(1, 2, 0).astype(np.float32), v[2].astype(np.float32)


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-size", type=int, default=384)
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    for name in movi_clips():
        saved = MOVI / f"{name}.flows{args.max_size}all.npz"
        motion_path = MOVI / f"{name}.pi4motion{args.max_size}.npy"
        if motion_path.exists():
            continue
        start = time.time()
        frames = np.load(MOVI / f"{name}.npy")
        if saved.exists():
            images = pi4_input(frames, args.max_size)
            with torch.inference_mode():
                motion = motion_saved(pi4_motion(model, images), images)
        else:
            flows, motion = measured_flows(model, frames, range(len(frames)), args.max_size)
            written(saved, lambda f: np.savez(f, **flows))
        written(motion_path, lambda f: np.save(f, motion))
        print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
