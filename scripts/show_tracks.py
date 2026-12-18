import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from genpoint3d.data.clips import load, split

LOST_PX = 16
SCALE = 1
PER_BODY = 120
STATIC = 150


def projected(cam, K):
    z = cam[..., 2]
    xy = cam[..., :2] / np.where(z > 0, z, 1)[..., None] * K[[0, 1], [0, 1]] + K[:2, 2]
    return xy, z


def body_lost(pred_cam, true_cam, body, moving, K):
    err = np.linalg.norm(pred_cam - true_cam, axis=-1) * K[0, 0] / np.maximum(true_cam[..., 2], 1e-6)
    return {b: np.median(err[:, body == b], axis=1) > LOST_PX for b in moving}


def panel(frame, label, xy, z, vis, colour, shown, lost, refound, true_xy, body, moving):
    H, W = frame.shape[:2]
    img = Image.fromarray(frame).resize((W * SCALE, H * SCALE), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    for n in shown:
        if z[n] <= 0:
            continue
        x, y = xy[n] * SCALE
        r = 4 if body[n] in moving else 3
        if vis[n]:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=tuple(colour[n]), outline=(0, 0, 0))
        else:
            draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=(255, 255, 255), width=1)
            draw.ellipse([x - r, y - r, x + r, y + r], outline=tuple(colour[n]), width=2)
    for b in moving:
        if not (lost[b] or refound[b]):
            continue
        n = body == b
        ok = z[n] > 0
        if not ok.any():
            continue
        where = true_xy[n][ok] * SCALE
        cx, cy = np.median(where, 0)
        rad = max(18, np.percentile(np.linalg.norm(where - [cx, cy], axis=1), 90) + 8)
        if lost[b]:
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 40, 40), width=3)
            px, py = np.median(xy[n][ok] * SCALE, 0)
            draw.line([px, py, cx, cy], fill=(255, 40, 40), width=2)
        else:
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(40, 255, 80), width=3)
    font = ImageFont.load_default(size=20)
    draw.rectangle([0, 0, 12 + draw.textlength(label, font=font), 30], fill=(0, 0, 0))
    draw.text((6, 4), label, fill=(255, 255, 255), font=font)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    paths = {path.name: path for path in split(Path.home() / "data", "val")}
    rng = np.random.default_rng(0)
    index = 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.clips:
        clip, truth = load(paths[name], "true", "tracking")
        T = len(clip.frames)
        K = clip.intrinsics
        body = truth.segment[truth.points]
        to_world = np.linalg.inv(clip.world_to_cam[:T])
        true_world = np.einsum("tij,tnj->tni", to_world[:, :3, :3], truth.tracks[:T]) + to_world[:, None, :3, 3]
        moves = np.linalg.norm(true_world - true_world[:1], axis=-1).max(0) > 0.05
        moving = [b for b in np.unique(body) if b > 0 and moves[body == b].mean() > 0.5]
        colour = clip.frames[clip.query_t, clip.query_xy[:, 1].astype(int), clip.query_xy[:, 0].astype(int)]
        shown = np.concatenate([rng.permutation(np.nonzero(body == b)[0])[:PER_BODY] for b in moving]
                               + [rng.permutation(np.nonzero(~np.isin(body, moving))[0])[:STATIC]])
        true_cam = truth.tracks[:T]
        true_xy, _ = projected(true_cam, K)
        sides = []
        for folder in (args.left, args.right):
            saved = np.load(folder / f"{name}.npz", allow_pickle=True)
            first = np.linalg.inv(clip.world_to_cam[0])
            world = np.einsum("ij,tnj->tni", first[:3, :3], saved["tracks"][:T]) + first[:3, 3]
            cam = np.einsum("tij,tnj->tni", clip.world_to_cam[:T, :3, :3], world) + clip.world_to_cam[:T, None, :3, 3]
            lost = body_lost(cam, true_cam, body, moving, K)
            refound = {b: np.r_[False, lost[b][:-1] & ~lost[b][1:]] for b in moving}
            refound = {b: refound[b] | np.r_[False, refound[b][:-1]] for b in moving}
            sides.append((cam, saved["visible"][:T], lost, refound))
            print(name, folder.name, {int(b): "".join("x" if l else "." for l in lost[b]) for b in moving}, flush=True)
        for t in range(T):
            imgs = []
            for (cam, vis, lost, refound), label in zip(sides, ("stage 1", "stage 2 (where to look)")):
                xy, z = projected(cam[t], K)
                imgs.append(panel(clip.frames[t], label, xy, z, vis[t], colour, shown,
                                  {b: lost[b][t] for b in moving}, {b: refound[b][t] for b in moving}, true_xy[t], body, moving))
            w, h = imgs[0].size
            sheet = Image.new("RGB", (2 * w + 8, h), (255, 255, 255))
            sheet.paste(imgs[0], (0, 0))
            sheet.paste(imgs[1], (w + 8, 0))
            sheet.save(args.out / f"{index:04d}.png")
            index += 1


main()
