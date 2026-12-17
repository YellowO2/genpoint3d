import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FRAMES = Path("~/scratch/cache/kubric_frames384").expanduser()
CLIPS = [f"{i:06d}" for i in range(10)]
GRID = 32
TOPK = 5
LAST_FRAMES = 7
WINDOW = 12
TEMPERATURE = 0.1
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def images(rgb, patch):
    side = GRID * patch
    video = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255)
    video = F.interpolate(video, size=(side, side), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    return video


def grid_features(tokens, frames):
    assert tokens.shape[-2] == GRID * GRID, tokens.shape
    return tokens.float().reshape(frames, GRID, GRID, -1).permute(0, 3, 1, 2)


def dino_runner(name):
    from transformers import AutoModel
    repo = {"dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m", "dinov2": "facebook/dinov2-large"}[name]
    patch = {"dinov3": 16, "dinov2": 14}[name]
    model = AutoModel.from_pretrained(repo, dtype=torch.float32).cuda().eval()
    prefix = 1 + getattr(model.config, "num_register_tokens", 0)

    def run(rgb):
        video = ((images(rgb, patch) - MEAN) / STD).cuda()
        last, middle = [], []
        for chunk in video.split(8):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=chunk, output_hidden_states=True)
                last.append(out.last_hidden_state[:, prefix:])
                if name == "dinov3":
                    assert len(out.hidden_states) == 25
                    middle.append(torch.cat([model.norm(out.hidden_states[i])[:, prefix:] for i in (12, 18)], -1))
        out = {f"{name}_vitl_last": grid_features(torch.cat(last), len(rgb))}
        if name == "dinov3":
            out["dinov3_vitl_layers_11_17"] = grid_features(torch.cat(middle), len(rgb))
        return out
    return run


def pi4_runner():
    from pi4 import Pi4
    from pi4.models.layers import patch_positions
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda().eval()

    def run(rgb):
        video = ((images(rgb, 16) - MEAN) / STD).cuda()
        frames = len(video)
        positions = patch_positions(frames, GRID, GRID, video.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.encoder(video)
            geometry, initial = model.geometry_decoder(tokens, positions, 1, frames)
            motion = model.motion_decoder(initial, geometry, positions, 1, frames)
        return {"pi4_encoder": grid_features(tokens, frames), "pi4_geometry_decoder": grid_features(geometry[:, 5:], frames),
                "pi4_motion_decoder": grid_features(motion[:, 5:], frames)}
    return run


def da3_runner():
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(Path("~/models/DA3NESTED-GIANT-LARGE-1.1").expanduser())).eval()
    backbone = model.model.da3.backbone.to(torch.bfloat16).cuda()
    del model
    embed = backbone.pretrained.embed_dim

    def run(rgb):
        video = ((images(rgb, 14) - MEAN) / STD).cuda().to(torch.bfloat16)[None]
        with torch.inference_mode():
            feats, _ = backbone(video)
        last = feats[-1][0][0]
        assert last.shape[-1] == 2 * embed, last.shape
        return {"da3_giant_backbone_last": grid_features(last[..., embed:], len(rgb))}
    return run


def window_mask():
    ys, xs = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    ys, xs = ys.flatten(), xs.flatten()
    near = ((ys[:, None] - ys[None]).abs() <= WINDOW) & ((xs[:, None] - xs[None]).abs() <= WINDOW)
    return near.float().cuda()


def propagate(features, first_labels, objects):
    frames = len(features)
    feats = F.normalize(features.cuda().flatten(2), dim=1)
    onehot = torch.stack([torch.from_numpy(first_labels == k) for k in objects]).float()[None]
    first_seg = F.adaptive_avg_pool2d(onehot, GRID).cuda().flatten(2)[0]
    near = window_mask()
    context = [(feats[0], first_seg)]
    queue = []
    predicted = []
    for t in range(1, frames):
        sources = context + queue
        keys = torch.stack([f for f, _ in sources])
        segs = torch.stack([s for _, s in sources])
        affinity = torch.exp(torch.einsum("cq,nck->nqk", feats[t], keys) / TEMPERATURE) * near
        affinity = affinity.permute(0, 2, 1).reshape(-1, GRID * GRID)
        floor = affinity.topk(TOPK, dim=0).values.min(0).values
        affinity = torch.where(affinity < floor, torch.zeros_like(affinity), affinity)
        affinity = affinity / affinity.sum(0, keepdim=True)
        seg = segs.permute(0, 2, 1).reshape(-1, len(objects)).T @ affinity
        queue = (queue + [(feats[t], seg)])[-LAST_FRAMES:]
        up = F.interpolate(seg.reshape(1, len(objects), GRID, GRID), size=first_labels.shape, mode="bilinear", align_corners=False)[0]
        predicted.append(up.argmax(0).cpu().numpy())
    return np.array(objects)[np.stack(predicted)]


def object_j(predicted, labels, objects):
    scores = []
    for k in objects:
        p, g = predicted == k, labels[1:] == k
        union = (p | g).sum((1, 2))
        inter = (p & g).sum((1, 2))
        scores.append(float(np.mean(np.where(union > 0, inter / np.maximum(union, 1), 1.0))))
    return scores


def picture(folder, out):
    from PIL import Image, ImageDraw
    name = CLIPS[0]
    rgb = np.load(FRAMES / f"{name}.npy")
    labels = np.load(FRAMES / f"{name}.labels.npy").astype(np.int64)
    palette = np.random.default_rng(0).integers(40, 255, (256, 3))
    palette[0] = 0
    rows = [("true", labels)]
    for path in sorted(folder.glob(f"*.{name}.masks.npy")):
        rows.append((path.name.removesuffix(f".{name}.masks.npy"), np.concatenate([labels[:1], np.load(path)])))
    side, label_width = 192, 230
    sheet = Image.new("RGB", (label_width + 4 * side, len(rows) * side), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (title, masks) in enumerate(rows):
        draw.text((6, r * side + side // 2), title, fill="black")
        for c, t in enumerate((0, 8, 16, 23)):
            frame = np.asarray(Image.fromarray(rgb[t]).resize((side, side)), dtype=np.float32)
            mask = np.asarray(Image.fromarray(masks[t].astype(np.uint8)).resize((side, side), Image.NEAREST))
            blend = np.where(mask[..., None] > 0, 0.45 * frame + 0.55 * palette[mask], frame)
            sheet.paste(Image.fromarray(blend.astype(np.uint8)), (label_width + c * side, r * side))
    sheet.save(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["dinov3", "dinov2", "pi4", "da3"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--picture", type=Path)
    args = parser.parse_args()
    if args.picture:
        picture(args.picture, args.out)
        return
    assert args.model, "--model or --picture"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    run = {"dinov3": lambda: dino_runner("dinov3"), "dinov2": lambda: dino_runner("dinov2"), "pi4": pi4_runner, "da3": da3_runner}[args.model]()
    print(f"{args.model} set up in {time.time() - start:.0f} s", flush=True)
    rows = []
    for name in CLIPS:
        rgb = np.load(FRAMES / f"{name}.npy")
        labels = np.load(FRAMES / f"{name}.labels.npy").astype(np.int64)
        assert labels.shape[1:] == (96, 96), labels.shape
        objects = [int(k) for k in np.unique(labels[0])]
        assert objects[0] == 0, objects
        torch.cuda.synchronize()
        tick = time.time()
        features = run(rgb)
        torch.cuda.synchronize()
        seconds = time.time() - tick
        for feature, values in features.items():
            predicted = propagate(values, labels[0], objects)
            if name == CLIPS[0]:
                np.save(args.out.parent / f"{feature}.{name}.masks.npy", predicted)
            j = object_j(predicted, labels, objects)
            rows.append({"feature": feature, "clip": name, "j_objects": j[1:], "j_background": j[0], "seconds": seconds})
            print(feature, name, f"J {np.mean(j[1:]):.3f}", f"{seconds:.1f} s", flush=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for feature in dict.fromkeys(r["feature"] for r in rows):
        mine = [r for r in rows if r["feature"] == feature]
        j = np.concatenate([r["j_objects"] for r in mine])
        print(f"{feature}\tJ {j.mean():.3f} over {len(j)} objects\t{np.mean([r['seconds'] for r in mine]):.2f} s a clip")


if __name__ == "__main__":
    main()
