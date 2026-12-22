import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import genpoint3d.old_pipeline.predict as P

SIZE = 360
SHOWN = 40
COLOURS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40)]


def view(points, axes, centre, span):
    xy = (points[..., list(axes)] - centre[list(axes)]) / span * SIZE + SIZE / 2
    xy[..., 1] = SIZE - xy[..., 1] if axes[1] == 2 else xy[..., 1]
    return xy


def frames(model, poses, surface, start):
    O, T = poses.shape[1:3]
    present = torch.ones(1, O, dtype=torch.bool, device="cuda")
    memory = torch.zeros(1, O, P.MEMORY, device="cuda")
    with torch.no_grad():
        for f in range(start - 1):
            _, target, mixed = model(poses[:, :, f], poses[:, :, f + 1], surface, present, memory)
            memory = model.remembered(memory, mixed, target, poses[:, :, f + 2], surface, present)
        state, guessed = (poses[:, :, start - 1], poses[:, :, start]), [poses[:, :, t] for t in range(start + 1)]
        for t in range(start + 1, T):
            state = (state[1], model(*state, surface, present, memory)[0])
            guessed.append(state[1])
    return torch.stack(guessed, 2)


def drawn(true, guessed, t, start, centre, span, font):
    panels = []
    for axes, name in (((0, 2), "side"), ((0, 1), "top")):
        img = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
        d = ImageDraw.Draw(img)
        if name == "side":
            floor = view(np.zeros((1, 3)), axes, centre, span)[0, 1]
            d.line([0, floor, SIZE, floor], fill=(90, 90, 90), width=2)
        for o in range(true.shape[0]):
            for x, y in view(true[o, t, :SHOWN], axes, centre, span):
                d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(185, 185, 185))
            for x, y in view(guessed[o, t, :SHOWN], axes, centre, span):
                d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=COLOURS[o % len(COLOURS)])
        d.text((6, 4), f"{name}, frame {t}" + ("  (watching)" if t <= start else "  (forecast)"), fill=(0, 0, 0), font=font)
        panels.append(img)
    out = Image.new("RGB", (SIZE * 2 + 6, SIZE), (0, 0, 0))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (SIZE + 6, 0))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictor", type=Path, required=True)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--start", type=int, default=4, help="last frame watched; the rest is forecast")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = P.Predict().cuda().eval()
    model.load_state_dict(torch.load(args.predictor))
    font = ImageFont.load_default(size=16)
    shots = []
    for poses, surface in P.clips(args.clips):
        poses, surface = poses[None].cuda(), surface[None].cuda()
        guessed = frames(model, poses, surface, args.start)
        true = P.moved(poses, surface[:, :, None])[0].cpu().numpy()
        guess = P.moved(guessed, surface[:, :, None])[0].cpu().numpy()
        low, high = true.reshape(-1, 3).min(0), true.reshape(-1, 3).max(0)
        span = 1.1 * max(high[:2] - low[:2])
        centre = (low + high) / 2
        centre[2] = span / 2 - 0.05 * span
        shots.append([drawn(true, guess, t, args.start, centre, span, font) for t in range(true.shape[1])])
    sheet = [Image.new("RGB", (shots[0][0].width, shots[0][0].height * len(shots) + 6 * (len(shots) - 1))) for _ in shots[0]]
    for t, page in enumerate(sheet):
        for k, s in enumerate(shots):
            page.paste(s[t], (0, k * (s[t].height + 6)))
    sheet[0].save(args.out, save_all=True, append_images=sheet[1:] + [sheet[-1]] * 6, duration=250, loop=0)


if __name__ == "__main__":
    main()
