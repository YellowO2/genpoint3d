import argparse
import colorsys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

import genpoint3d.model.tracker.network as net
from genpoint3d.model.tracker.train import Model, CLIP
from genpoint3d.model.tracker.data import scene, clip_inputs

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", required=True)
p.add_argument("--clip", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps-out", help="also draw one still object's outputs at the key steps, as PREFIX_A.png to PREFIX_E.png (docs/tracker.html)")
p.add_argument("--frame", type=int, default=12)
args = p.parse_args()
target = args.frame
state = {"frame": -1, "looked": [], "lifted": [], "fitted": []}
frames_step, looked, lifted, fitted = net.Tracker.frames_step, net.Tracker.looked, net.Tracker.lifted, net.fitted


def kept_frames_step(self, frames, *rest, **kwargs):
    state["frame"] = int(frames.flatten()[0])
    return frames_step(self, frames, *rest, **kwargs)


def kept_looked(old, spot, then, volume, radius):
    out = looked(old, spot, then, volume, radius)
    if state["frame"] == target:
        state["looked"].append(out[..., :(2 * net.LOOK_RADIUS + 1) ** 2].detach().float().cpu())
    return out


def kept_lifted(old, where, then, offset, radius):
    if state["frame"] == target:
        state["lifted"].append((where + offset / where.new_tensor(old[1].shape[-1:-3:-1]).float()).detach().float().cpu())
    return lifted(old, where, then, offset, radius)


def kept_fitted(found, xyz, weight, position, rotation, radius):
    new_position, new_rotation = fitted(found, xyz, weight, position, rotation, radius)
    if state["frame"] == target:
        state["fitted"].append(tuple(x.detach().float().cpu() for x in (found, xyz, weight, new_position, new_rotation, radius)))
    return new_position, new_rotation


net.Tracker.frames_step, net.Tracker.looked, net.Tracker.lifted, net.fitted = kept_frames_step, staticmethod(kept_looked), staticmethod(kept_lifted), kept_fitted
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
if args.steps_out:
    found, xyz, weight, position, rotation, radius = state["fitted"][-1]
    N = xyz.shape[2] // 2
    c, R, r_all = s["centres"], s["rotations"], s["radius"]
    moved = (c - c[:1]).norm(dim=-1).amax(0) / r_all
    k = int(torch.where(moved < 0.01, weight[0].sum(-1), torch.zeros_like(moved)).argmax())
    w = weight[0, k, N:]
    r = radius[0, k]
    G = net.GRID
    shift = net.CNN_PIXEL / batch["xyz_map"].shape[-1]
    on = w > 0.1 * w.max()
    examples = np.argsort(-w.numpy())[:40][[0, 13, 26, 39]]
    colours = ["#e6194b", "#3cb44b", "#4363d8", "#f58231"]

    figures = {letter: plt.subplots(figsize=shape) for letter, shape in (("A", (4, 4)), ("C", (4, 4)), ("D", (4, 4.9)), ("E", (4.6, 3)))}
    figures["B"] = plt.subplots(2, 2, figsize=(4, 4))
    axes = [figures[letter][1] for letter in "ACDE"]
    for ax in axes[:2]:
        ax.axis("off")
    L = 2 * net.LOOK_RADIUS + 1
    similarity = state["looked"][-1][0, k]
    for ax, colour, n in zip(figures["B"][1].flat, colours, examples):
        ax.imshow(similarity[n].view(L, L).numpy(), cmap="magma")
        ax.add_patch(plt.Rectangle((net.LOOK_RADIUS - 0.5, net.LOOK_RADIUS - 0.5), 1, 1, fill=False, ec="white", lw=1.5))
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_edgecolor(colour)
            side.set_linewidth(3)
    figures["B"][0].suptitle("similarity in frame 0, 7x7 around where\nthe pose puts each square (white box)", fontsize=10)


    def show_crop(ax, image, window, pad=0.35):
        x0, y0, x1, y1 = window
        px, py = pad * (x1 - x0), pad * (y1 - y0)
        ax.imshow(image)
        ax.set_xlim(x0 - px, x1 + px)
        ax.set_ylim(y1 + py, y0 - py)


    window = out["window"][0, target, k].float().cpu().numpy() * size
    show_crop(axes[0], frames[target], window)
    x0, y0, x1, y1 = window
    for i in range(G + 1):
        axes[0].plot([x0 + i * (x1 - x0) / G] * 2, [y0, y1], color="white", lw=0.4, alpha=0.6)
        axes[0].plot([x0, x1], [y0 + i * (y1 - y0) / G] * 2, color="white", lw=0.4, alpha=0.6)
    for colour, n in zip(colours, examples):
        cx, cy = x0 + (n % G + 0.5) * (x1 - x0) / G, y0 + (n // G + 0.5) * (y1 - y0) / G
        axes[0].add_patch(plt.Rectangle((cx - (x1 - x0) / G / 2, cy - (y1 - y0) / G / 2), (x1 - x0) / G, (y1 - y0) / G, fill=False, ec=colour, lw=2))
    axes[0].set_title(f"frame {target}, cut into 16x16 squares")

    spots = (state["lifted"][-1][0, k] - shift).numpy() * size
    show_crop(axes[1], frames[0], out["window"][0, 0, k].float().cpu().numpy() * size)
    for colour, n in zip(colours, examples):
        axes[1].plot(*spots[n], "o", ms=9, mfc="none", mec=colour, mew=2)
    axes[1].set_title("frame 0: where each square is found")

    a = batch["camera"][0, target, :, :3].float().cpu()
    back = torch.nn.functional.normalize(a[2], dim=0)
    down = torch.nn.functional.normalize(a[1] - (a[1] @ back) * back, dim=0)
    right = torch.cross(down, back, dim=0)
    p = position[0, k]
    now = xyz[0, k, N:]
    placed = torch.einsum("ij,nj->ni", rotation[0, k], found[0, k, N:] * r) + p
    top = lambda q: torch.stack([(q - p) @ right, (q - p) @ back], -1).numpy() / float(r)
    now2, placed2 = top(now[on]), top(placed[on])
    MAG = 10
    axes[2].scatter(now2[:, 0], now2[:, 1], s=8, c="grey")
    for q0, q1 in zip(now2, placed2):
        end = q0 + MAG * (q1 - q0)
        axes[2].plot([q0[0], end[0]], [q0[1], end[1]], color="#f58231", lw=0.8)
    for colour, n in zip(colours, examples):
        q0, q1 = top(now[n][None])[0], top(placed[n][None])[0]
        end = q0 + MAG * (q1 - q0)
        axes[2].plot([q0[0], end[0]], [q0[1], end[1]], color=colour, lw=2.5)
        axes[2].plot(*q0, "o", color=colour, ms=5)
    axes[2].set_aspect("equal")
    axes[2].set_xlabel("left - right (radii)")
    axes[2].set_ylabel("near - far (radii)")
    axes[2].invert_yaxis()
    axes[2].set_title("seen from above: dot = square now,\nline = gap to its frame-0 point (x10)", fontsize=10)

    error = ((out["position"][0, :, k].float().cpu() - c[:, k]).norm(dim=-1) / r_all[k]).numpy()
    Rp, Rt = out["rotation"][0, :, k].float().cpu().double(), R[:, k].double()
    turn = torch.rad2deg(torch.acos(((Rp.transpose(-1, -2) @ Rt).diagonal(dim1=-2, dim2=-1).sum(-1).sub(1) / 2).clamp(-1, 1))).numpy()
    axes[3].plot(error, color="black", label="position (radii)")
    axes[3].set_xlabel("frame")
    axes[3].set_ylabel("position error (radii)")
    axes[3].axvline(target, color="grey", lw=0.6)
    twin = axes[3].twinx()
    twin.plot(turn, color="#4363d8", label="rotation (deg)")
    twin.set_ylabel("rotation error (deg)", color="#4363d8")
    axes[3].set_title("this still object's error (should be 0)", fontsize=10)
    for letter, (fig, _) in sorted(figures.items()):
        fig.tight_layout()
        fig.savefig(f"{args.steps_out}_{letter}.png", dpi=110)
    print("saved", args.steps_out, "A to E, still object", k, flush=True)
