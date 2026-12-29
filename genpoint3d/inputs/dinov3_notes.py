# DINOv3's notes for the first picture of each scene, on Pi4's own patch grid
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import DINOv3ViTModel

from genpoint3d.inputs.pi4_tokens import pictures_of, written

WEIGHTS, PATCH = "facebook/dinov3-vitl16-pretrain-lvd1689m", 16
LAYERS = {f"dinov3at{depth}_": depth for depth in (18, 21, 22, 23, 24)}


@torch.inference_mode()
def dinov3_notes(model, pictures, layers=LAYERS):
    mean, deviation = (torch.tensor(x, device=pictures.device).view(3, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    images = (pictures.permute(0, 3, 1, 2).float() / 255 - mean) / deviation
    x, places, said = model.embeddings(images), model.rope_embeddings(images), {}
    for depth, layer in enumerate(model.model.layer, 1):
        x = layer(x, position_embeddings=places)
        said[depth] = x
    side = pictures.shape[1] // PATCH
    patches = {kind: said[depth][:, 1 + model.config.num_register_tokens:] for kind, depth in layers.items()}
    return {kind: torch.nn.functional.layer_norm(x, x.shape[-1:]).unflatten(1, (side, side)) for kind, x in patches.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--spread", type=Path, required=True)
    p.add_argument("--unseen", nargs="+", required=True)
    p.add_argument("--first", type=int)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    model = DINOv3ViTModel.from_pretrained(WEIGHTS, local_files_only=True).to(args.device).eval()
    names = sorted(f.name.split(".")[0] for f in args.folder.glob("*.scene.npz"))[:args.first]
    totals = []
    for i in range(0, len(names), 8):
        some = names[i:i + 8]
        pictures = np.stack([pictures_of(args.folder, name)[0] for name in some])
        with torch.autocast(args.device, dtype=torch.bfloat16):
            notes = dinov3_notes(model, torch.from_numpy(pictures).to(args.device))
        for kind, said in notes.items():
            assert said.isfinite().all()
            for name, one in zip(some, said.half().cpu().numpy()):
                written(args.folder / f"{name}.{kind}{pictures.shape[1]}.npy", lambda f: np.save(f, one[None]))
        every = torch.stack(list(notes.values()), 1).double()
        totals += [torch.stack([one.mean((1, 2)), one.square().mean((1, 2))]) for name, one in zip(some, every) if not name.startswith(tuple(args.unseen))]
    middle, square = torch.stack(totals).mean(0).cpu().numpy()
    np.savez(args.spread, layers=list(LAYERS.values()), notes_middle=middle.astype(np.float32), notes_spread=np.sqrt(square - middle ** 2).astype(np.float32))
    print(len(names), "scenes,", len(totals), "in the spread")


if __name__ == "__main__":
    main()
