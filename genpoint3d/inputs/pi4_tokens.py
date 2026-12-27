# Pi4's tokens for each cached clip: what its encoder says, the motion tokens its track head reads (whole, or before the last two passes with the geometry they read), and where its camera head puts the camera
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from genpoint3d.model.data import KUBRIC_VAL, MOVI, listed, movi_clips, pi4_size
from genpoint3d.model.pi4_layers import BLOCKS, LATE, REGISTERS, Pi4Reader

KINDS = ("pi4enc", "pi4motion", "pi4camera", "pi4late", "pi4geometry")


def pi4_input(frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    return torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()


def pictures_of(folder, name):
    strip = folder / f"{name}.png"
    if not strip.exists():
        return np.load(folder / f"{name}.npy")
    with Image.open(strip) as pictures:
        return np.asarray(pictures).reshape(-1, pictures.width, pictures.width, 3)


def written(path, write):
    unfinished = path.with_name(f".{os.getpid()}.{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def pi4_encoded(model, images):
    mean = images.new_tensor((0.485, 0.456, 0.406)).reshape(1, 1, 3, 1, 1)
    deviation = images.new_tensor((0.229, 0.224, 0.225)).reshape(1, 1, 3, 1, 1)
    tokens = model.encoder(((images - mean) / deviation).flatten(0, 1))
    registers = model.geometry_decoder.register_tokens[0].expand(len(tokens), -1, -1)
    return dict(pi4enc=torch.cat((registers, tokens), dim=1))


def freeze(folder, name):
    frozen = folder.with_name(f"{folder.name}_frozen")
    frozen.mkdir(exist_ok=True)
    pictures = pictures_of(folder, name)
    written(frozen / f"{name}.npy", lambda f: np.save(f, np.repeat(pictures[:1], len(pictures), 0)))
    return frozen, name


@torch.inference_mode()
def pi4_tokens(model, images, kinds):
    B, T, _, H, W = images.shape
    with torch.autocast("cuda", dtype=torch.bfloat16):
        saved = pi4_encoded(model, images)
        camera = {}
        if set(kinds) - {"pi4enc"}:
            positions = BLOCKS.patch_positions(B * T, H // 16, W // 16, images.device)
            tokens, initial = model.geometry_decoder(saved["pi4enc"][:, REGISTERS:], positions, B, T)
            passes = []
            watched = model.motion_decoder.global_block.register_forward_hook(lambda block, given, said: passes.append(said))
            motion = model.motion_decoder(initial, tokens, positions, B, T)[:, REGISTERS:]
            watched.remove()
            saved |= dict(pi4motion=motion.reshape(T, H // 16, W // 16, -1), pi4late=passes[LATE - 1].reshape(tokens.shape), pi4geometry=tokens)
            with torch.autocast("cuda", enabled=False):
                poses = model.camera_head(tokens, positions).double()
            camera = dict(pi4camera=(torch.linalg.inv(poses[0]) @ poses).float())
    return {kind: said.half() for kind, said in saved.items()} | camera


def saved_tokens(model, folder, name, kinds, size):
    paths = {kind: folder / f"{name}.{kind}{size}.npy" for kind in kinds}
    if all(p.exists() for p in paths.values()):
        return False
    images = pi4_input(pictures_of(folder, name), size)
    tokens = pi4_tokens(model, images, kinds)
    for kind, path in paths.items():
        if not path.exists():
            written(path, lambda f: np.save(f, tokens[kind].cpu().numpy()))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="*")
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--frozen", nargs="+", default=[])
    p.add_argument("--kinds", nargs="+", default=list(KINDS[:3]), choices=KINDS)
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    model = Pi4Reader().cuda()
    clips = sorted(listed(args.clips) or movi_clips(), key=lambda n: (MOVI / f"{n}.{args.kinds[0]}{args.size}.npy").exists())
    jobs = [freeze(MOVI.parent / "blocks384", n) for n in args.frozen] or [(KUBRIC_VAL, f"{i:06d}") for i in range(args.val)] + [(MOVI, n) for n in clips]
    for folder, name in jobs:
        start = time.time()
        if saved_tokens(model, folder, name, args.kinds, args.size):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
