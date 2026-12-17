# Pi4's track head: the measured flow from every frame to every other frame
import argparse
import time

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4

from genpoint3d.external.pi4.score_on_harness import pi4_flows, pi4_size
from genpoint3d.model.fourd.data import MOVI, movi_clips


def measured_flows(model, frames, query_frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    images = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()
    flows = {}
    for a, tracks_2d, visibility in pi4_flows(model, images, sorted(set(query_frames))):
        dense = tracks_2d[0].float().cpu().numpy()
        seen = visibility[0].float().cpu().numpy()
        for t in (t for t in range(T) if t != a):
            flows[f"{a}_{t}"] = np.stack([dense[t, ..., 0], dense[t, ..., 1], seen[t]]).astype(np.float16)
    return flows


class SavedFlows:
    def __init__(self, path):
        self.saved = np.load(path)

    def __getitem__(self, pair):
        v = self.saved[f"{pair[0]}_{pair[1]}"]
        return v[:2].transpose(1, 2, 0).astype(np.float32), v[2].astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-size", type=int, default=384)
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    for name in movi_clips():
        saved = MOVI / f"{name}.flows{args.max_size}all.npz"
        if saved.exists():
            continue
        start = time.time()
        frames = np.load(MOVI / f"{name}.npy")
        unfinished = saved.with_name(f".{saved.name}")
        with open(unfinished, "wb") as f:
            np.savez(f, **measured_flows(model, frames, range(len(frames)), args.max_size))
        unfinished.rename(saved)
        print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
