import argparse
import colorsys

import numpy as np
import torch
from PIL import Image, ImageDraw

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.data import clip_inputs, near, point_inputs, scene
from genpoint3d.model.tracker.network import carried, membership
from genpoint3d.model.tracker.train import CLIP, Model

POINTS = 300


def run(net, batch):
    out = net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
    return carried(out["rotation"], out["position"], batch["anchor"], batch["query_t"]), membership(out["window"], out["mask"], batch["query_t"], batch["uv"]), out


def colour(k, n):
    return tuple(int(255 * x) for x in colorsys.hsv_to_rgb(k / max(n, 1), 0.9, 1.0))


def on_image(xyz, camera, size):
    x = np.einsum("ij,nj->ni", camera[:, :3], xyz) + camera[:, 3]
    return x[:, :2] / np.maximum(x[:, 2:], 1e-6) * size, x[:, 2] > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    weights = torch.load(args.model, map_location="cpu")
    trains_cnn = any(k.startswith("encoder.") for k in weights)
    model = Model(len(weights["round_code"]), True if trains_cnn else None)
    model.net.load_state_dict(weights)
    s = scene(args.clip, images=trains_cnn)
    saved = s["saved"]
    anchor, query_t = saved["anchor_metric"].float(), saved["query_t"].long()
    i = torch.nonzero(near(s, anchor, query_t))[:, 0]
    i = i[torch.randperm(len(i), generator=torch.Generator().manual_seed(0))[:POINTS]]
    batch = clip_inputs(s, model.device) | point_inputs(s, anchor[i], query_t[i], saved["query_uv"][i], model.device)
    with torch.no_grad(), model.autocast():
        paths, member, out = run(model.net, batch)
    S = out["position"].shape[2]
    slot = member[0].argmax(-1)
    rows = torch.arange(len(i), device=slot.device)
    padded = torch.cat([paths[0], torch.zeros_like(paths[0][:, :, :1])], 2)
    predicted = (padded[:, rows, slot] * TRAJ_SCALE_DISP + batch["anchor"][0]).float().cpu().numpy()
    truth = (saved["traj_metric"][:, i].float() / s["unit"]).numpy()
    frames, camera = np.load(s["frames_dir"] / f"{args.clip}.npy"), s["camera"].numpy()
    windows, masks, boxes = out["window"][0].float().cpu().numpy(), out["mask"][0].float().cpu().numpy(), s["boxes"].numpy()
    size = frames.shape[1]
    images = []
    for t in range(len(frames)):
        image = Image.fromarray(frames[t]).convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for k in range(S):
            x0, y0, x1, y1 = (windows[t, k] * size).tolist()
            w, h = (x1 - x0) / masks.shape[-1], (y1 - y0) / masks.shape[-2]
            on = 1 / (1 + np.exp(-masks[t, k]))
            for r in range(masks.shape[-2]):
                for c in range(masks.shape[-1]):
                    draw.rectangle([x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h], fill=colour(k, S) + (int(90 * on[r, c]),))
            draw.rectangle([x0, y0, x1, y1], outline=colour(k, S) + (255,), width=2)
            if s["boxed"][t, k]:
                draw.rectangle((boxes[t, k] * size).tolist(), outline=(255, 255, 255, 200), width=1)
        guess, seen_guess = on_image(predicted[t], camera[t], size)
        real, seen_real = on_image(truth[t], camera[t], size)
        for n in range(len(i)):
            if not (seen_guess[n] and seen_real[n]):
                continue
            draw.line([*real[n], *guess[n]], fill=(255, 255, 255, 160), width=1)
            draw.ellipse([*(real[n] - 2), *(real[n] + 2)], fill=(255, 255, 255, 255))
            k = int(slot[n])
            draw.ellipse([*(guess[n] - 3), *(guess[n] + 3)], fill=(colour(k, S) if k < S else (128, 128, 128)) + (255,))
        draw.text((6, 6), f"frame {t}", fill=(255, 255, 255, 255))
        images.append(Image.alpha_composite(image, layer).convert("RGB"))
    images[0].save(args.out, save_all=True, append_images=images[1:], duration=250, loop=0)
    print(f"saved {args.out}: {len(images)} frames, {S} objects, {len(i)} points")


if __name__ == "__main__":
    main()
