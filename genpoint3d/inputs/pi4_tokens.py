# Pi4's tokens for each cached clip: the geometry tokens its point head reads and the motion tokens its track head reads
import argparse
import time

import numpy as np
import torch
from pi4 import Pi4

from genpoint3d.external.pi4.score_on_harness import pi4_motion
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips
from genpoint3d.model.fourd.flows import motion_saved, pi4_input, written

MAX_SIZE = 384


def pi4_tokens(model, images):
    geometry = {}
    hook = model.geometry_decoder.register_forward_hook(lambda module, inputs, output: geometry.update(tokens=output[0]))
    with torch.inference_mode():
        motion = pi4_motion(model, images)
    hook.remove()
    return {"pi4geometry": geometry["tokens"][:, 5:], "pi4motion": motion}


def saved_tokens(model, folder, name):
    paths = {kind: folder / f"{name}.{kind}{MAX_SIZE}.npy" for kind in ("pi4geometry", "pi4motion")}
    if all(p.exists() for p in paths.values()):
        return False
    images = pi4_input(np.load(folder / f"{name}.npy"), MAX_SIZE)
    for kind, tokens in pi4_tokens(model, images).items():
        if not paths[kind].exists():
            written(paths[kind], lambda f: np.save(f, motion_saved(tokens, images)))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--movi", type=int)
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    jobs = [(KUBRIC_VAL, f"{i:06d}") for i in range(args.val)] + [(MOVI, n) for n in movi_clips()[:args.movi]]
    for folder, name in jobs:
        start = time.time()
        if saved_tokens(model, folder, name):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
