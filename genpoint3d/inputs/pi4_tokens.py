# Pi4's tokens for each cached clip: the geometry tokens its point head reads, the motion tokens its track head reads, and the tokens going into the geometry decoder's first and last steps
import argparse
import time

import numpy as np
import torch
from pi4 import Pi4

from genpoint3d.external.pi4.score_on_harness import pi4_motion
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips
from genpoint3d.model.fourd.flows import motion_saved, pi4_input, written

MAX_SIZE = 384
LAST_STEPS = 4
KINDS = ("pi4geometry", "pi4motion", "pi4mid")


def pi4_tokens(model, images):
    T = images.shape[1]
    decoder = model.geometry_decoder
    saved, steps = {}, []

    def after_step(module, inputs, output):
        steps.append(None)
        if len(steps) == 16 - LAST_STEPS:
            saved["pi4mid"] = output.reshape(T, -1, output.shape[-1])

    hooks = [decoder.global_block.register_forward_hook(after_step),
             decoder.register_forward_hook(lambda module, inputs, output: saved.update(pi4geometry=output[0][:, 5:], pi4enc=output[1]))]
    with torch.inference_mode():
        saved["pi4motion"] = pi4_motion(model, images)
    for hook in hooks:
        hook.remove()
    return saved


def tokens_saved(kind, tokens, images):
    if kind in ("pi4mid", "pi4enc"):
        return tokens.half().cpu().numpy()
    return motion_saved(tokens, images)


def saved_tokens(model, folder, name, kinds):
    paths = {kind: folder / f"{name}.{kind}{MAX_SIZE}.npy" for kind in kinds}
    if all(p.exists() for p in paths.values()):
        return False
    images = pi4_input(np.load(folder / f"{name}.npy"), MAX_SIZE)
    tokens = pi4_tokens(model, images)
    for kind, path in paths.items():
        if not path.exists():
            written(path, lambda f: np.save(f, tokens_saved(kind, tokens[kind], images)))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--movi", type=int)
    p.add_argument("--enc", action="store_true", help="also the decoder's input tokens, pi4enc")
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    clips = movi_clips()[:args.movi]
    clips = sorted(clips, key=lambda n: (MOVI / f"{n}.pi4motion{MAX_SIZE}.npy").exists())
    jobs = [(KUBRIC_VAL, f"{i:06d}") for i in range(args.val)] + [(MOVI, n) for n in clips]
    for folder, name in jobs:
        start = time.time()
        if saved_tokens(model, folder, name, KINDS + ("pi4enc",) * args.enc):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
