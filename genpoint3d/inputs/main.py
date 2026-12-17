"""Step 1, generate data and priors: the camera and depth of each frame, saved where data/clips.py's estimated inputs read them.
  DEPTHPRO2_CHECKPOINT_DIR=... python -m genpoint3d.inputs.main ~/data/kubric/000000 ..."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from genpoint3d.data.clips import is_tapvid3d, kubric, tapvid3d, vipe_file
from genpoint3d.inputs.Vipe import Vipe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    args = p.parse_args()
    vipe = Vipe()
    for path in args.clips:
        clip = (tapvid3d if is_tapvid3d(path) else kubric)(path)[0]
        out = vipe_file(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **asdict(vipe(clip.frames, clip.fps)))
        print(f"{clip.name}: {len(clip.frames)} frames to {out}", flush=True)


if __name__ == "__main__":
    main()
