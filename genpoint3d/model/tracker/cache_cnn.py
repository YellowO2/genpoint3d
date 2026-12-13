import argparse

import numpy as np
import torch

from genpoint3d.model.tracker.data import CACHES, CNN
from genpoint3d.week14.train.model.BasicEncoder import BasicEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cnn", required=True, help="TAPIP3D's CNN (genpoint3d/external/tapip3d/extract_finder.py)")
    args = p.parse_args()
    cnn = BasicEncoder(128)
    cnn.load_state_dict({k[len("fnet."):]: v for k, v in torch.load(args.cnn, map_location="cpu").items() if k.startswith("fnet.")})
    cnn = cnn.cuda().eval()
    for frames_dir in CACHES.values():
        names = sorted(p.name.removesuffix(".npy") for p in frames_dir.glob("*.npy") if p.name.count(".") == 1)
        todo = [name for name in names if not (frames_dir / f"{name}{CNN}").exists()]
        print(f"{frames_dir}: {len(names)} clips, {len(todo)} to do", flush=True)
        for i, name in enumerate(todo, 1):
            frames = torch.from_numpy(np.load(frames_dir / f"{name}.npy")).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                maps = cnn(frames.permute(0, 3, 1, 2).float() / 127.5 - 1.0)
            unfinished = frames_dir / f".{name}.cnn.npy"
            np.save(unfinished, maps.half().cpu().numpy())
            unfinished.rename(frames_dir / f"{name}{CNN}")
            if i % 200 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
