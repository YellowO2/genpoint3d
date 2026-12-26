# Pi4's tokens for each cached clip: what its encoder says, the motion tokens its track head reads, and where its camera head puts the camera
import argparse
import time

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4
from pi4.models.layers import patch_positions

from genpoint3d.model.data import KUBRIC_VAL, MOVI, movi_clips, pi4_size

MAX_SIZE = 384
KINDS = ("pi4enc", "pi4motion", "pi4camera")


def pi4_input(frames, max_size):
    T, H0, W0 = frames.shape[:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in frames])
    return torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()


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


@torch.inference_mode()
def pi4_tokens(model, images, kinds):
    B, T, _, H, W = images.shape
    with torch.autocast("cuda", dtype=torch.bfloat16):
        saved = pi4_encoded(model, images)
        camera = {}
        if {"pi4motion", "pi4camera"} & set(kinds):
            positions = patch_positions(B * T, H // 16, W // 16, images.device)
            tokens, initial = model.geometry_decoder(saved["pi4enc"][:, 5:], positions, B, T)
            motion = model.motion_decoder(initial, tokens, positions, B, T)[:, 5:]
            saved["pi4motion"] = motion.reshape(T, H // 16, W // 16, -1)
            with torch.autocast("cuda", enabled=False):
                poses = model.camera_head(tokens, positions).double()
            camera = dict(pi4camera=(torch.linalg.inv(poses[0]) @ poses).float())
    return {kind: said.half() for kind, said in saved.items()} | camera


def saved_tokens(model, folder, name, kinds):
    paths = {kind: folder / f"{name}.{kind}{MAX_SIZE}.npy" for kind in kinds}
    if all(p.exists() for p in paths.values()):
        return False
    images = pi4_input(np.load(folder / f"{name}.npy"), MAX_SIZE)
    tokens = pi4_tokens(model, images, kinds)
    for kind, path in paths.items():
        if not path.exists():
            written(path, lambda f: np.save(f, tokens[kind].cpu().numpy()))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--movi", type=int)
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    clips = movi_clips()[:args.movi]
    clips = sorted(clips, key=lambda n: (MOVI / f"{n}.{args.kinds[0]}{MAX_SIZE}.npy").exists())
    jobs = [(KUBRIC_VAL, f"{i:06d}") for i in range(args.val)] + [(MOVI, n) for n in clips]
    for folder, name in jobs:
        start = time.time()
        if saved_tokens(model, folder, name, args.kinds):
            print(name, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
