import argparse
import colorsys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from genpoint3d.model.tracker.train import Model, CLIP
from genpoint3d.model.tracker.data import scene, clip_inputs

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", required=True)
p.add_argument("--clip", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
model = Model(2, root=Path(args.data))
model.net.load_state_dict(torch.load(args.model, map_location=model.device))
model.net.eval()
name = args.clip
s = scene(name, fresh=True)
batch = clip_inputs(s, model.device)
with torch.no_grad(), model.autocast():
    out = model.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
frames = np.load(s["frames_dir"] / f"{name}.npy")
windows, masks = out["window"][0].float().cpu().numpy(), out["mask"][0].float().cpu().numpy()
S, size = masks.shape[1], frames.shape[1]
colour = lambda k: tuple(int(255 * x) for x in colorsys.hsv_to_rgb(k / max(S, 1), 0.9, 1.0))
picked = (0, 8, 16, len(frames) - 1)
sheet = Image.new("RGB", (size * len(picked) + 8 * (len(picked) - 1), 2 * size + 8), (0, 0, 0))
for i, t in enumerate(picked):
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for k in range(S):
        x0, y0, x1, y1 = (windows[t, k] * size).tolist()
        w, h = (x1 - x0) / masks.shape[-1], (y1 - y0) / masks.shape[-2]
        on = 1 / (1 + np.exp(-masks[t, k]))
        for r in range(masks.shape[-2]):
            for c in range(masks.shape[-1]):
                draw.rectangle([x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h], fill=colour(k) + (int(255 * on[r, c]),))
    over = Image.alpha_composite(Image.fromarray(frames[t]).convert("RGBA"), Image.blend(Image.new("RGBA", (size, size), (0, 0, 0, 0)), layer, 0.6))
    alone = Image.alpha_composite(Image.new("RGBA", (size, size), (0, 0, 0, 255)), layer)
    for img in (over, alone):
        ImageDraw.Draw(img).text((6, 6), f"{name} frame {t}", fill=(255, 255, 255, 255))
    sheet.paste(over.convert("RGB"), (i * (size + 8), 0))
    sheet.paste(alone.convert("RGB"), (i * (size + 8), size + 8))
sheet.save(args.out)
print("saved", args.out, S, "objects", flush=True)
