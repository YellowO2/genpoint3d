# Pi4's tokens for each cached clip: the geometry tokens its point head reads, the motion tokens its track head reads, the tokens going into the geometry decoder's first and last steps, the tokens going into the motion decoder's last passes, the geometry registers, and Pi4's rough ray and log depth of every fourth pixel
import argparse
import time

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4
from pi4.models.layers import patch_positions

from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI, movi_clips, pi4_size

MAX_SIZE = 384
LAST_STEPS = 4
LAST_MOTION_PASSES = 2
KINDS = ("pi4geometry", "pi4motion", "pi4mid")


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


def pi4_input(frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    return torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()


def motion_saved(motion, images):
    T, _, H, W = images.shape[1:]
    return motion.float().reshape(T, H // 16, W // 16, -1).half().cpu().numpy()


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def pi4_encoded(model, images):
    mean = images.new_tensor((0.485, 0.456, 0.406)).reshape(1, 1, 3, 1, 1)
    deviation = images.new_tensor((0.229, 0.224, 0.225)).reshape(1, 1, 3, 1, 1)
    tokens = model.encoder(((images - mean) / deviation).flatten(0, 1))
    registers = model.geometry_decoder.register_tokens[0].expand(len(tokens), -1, -1)
    return dict(pi4enc=torch.cat((registers, tokens), dim=1))


def pi4_tokens(model, images, kinds):
    if set(kinds) == {"pi4enc"}:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            return pi4_encoded(model, images)
    T = images.shape[1]
    decoder = model.geometry_decoder
    saved, steps = {}, []

    def after_step(module, inputs, output):
        steps.append(None)
        if len(steps) == 16 - LAST_STEPS:
            saved["pi4mid"] = output.reshape(T, -1, output.shape[-1])

    passes = []

    def after_pass(module, inputs, output):
        passes.append(None)
        if len(passes) == 8 - LAST_MOTION_PASSES:
            saved["pi4late"] = output.reshape(T, -1, output.shape[-1])

    hooks = [model.motion_decoder.global_block.register_forward_hook(after_pass), decoder.global_block.register_forward_hook(after_step),
             decoder.register_forward_hook(lambda module, inputs, output: saved.update(pi4geometry=output[0][:, 5:], pi4registers=output[0][:, :5], pi4enc=output[1]))]
    with torch.inference_mode():
        saved["pi4motion"] = pi4_motion(model, images)
    for hook in hooks:
        hook.remove()
    return saved


def tokens_saved(kind, tokens, images):
    if kind in ("pi4mid", "pi4enc", "pi4late", "pi4registers"):
        return tokens.half().cpu().numpy()
    return motion_saved(tokens, images)


@torch.inference_mode()
def rough_points(model, geometry):
    frames = [model.point_head(tokens, MAX_SIZE, MAX_SIZE)[:2] for tokens in torch.from_numpy(geometry).cuda().flatten(1, 2).split(8)]
    return torch.cat([torch.cat([rays, log_depth[..., None]], -1)[:, 2::4, 2::4] for rays, log_depth in frames])


def saved_tokens(model, folder, name, kinds):
    paths = {kind: folder / f"{name}.{kind}{MAX_SIZE}.npy" for kind in kinds}
    if all(p.exists() for p in paths.values()):
        return False
    if kinds == ["pi4rough"]:
        points = rough_points(model, np.load(folder / f"{name}.pi4geometry{MAX_SIZE}.npy"))
        written(paths["pi4rough"], lambda f: np.save(f, points.half().cpu().numpy()))
        return True
    images = pi4_input(np.load(folder / f"{name}.npy"), MAX_SIZE)
    tokens = pi4_tokens(model, images, kinds)
    for kind, path in paths.items():
        if not path.exists():
            written(path, lambda f: np.save(f, tokens_saved(kind, tokens[kind], images)))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--movi", type=int)
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS + ("pi4enc", "pi4late", "pi4registers", "pi4rough"))
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4")
    (model.point_head if args.kinds == ["pi4rough"] else model).cuda()
    clips = movi_clips()[:args.movi]
    clips = sorted(clips, key=lambda n: (MOVI / f"{n}.{args.kinds[0]}{MAX_SIZE}.npy").exists())
    jobs = [(KUBRIC_VAL, f"{i:06d}") for i in range(args.val)] + [(MOVI, n) for n in clips]
    for folder, name in jobs:
        start = time.time()
        if saved_tokens(model, folder, name, args.kinds):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
