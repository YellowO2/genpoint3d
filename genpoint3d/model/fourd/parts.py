# correct box: the object's points carry what they look like; whole-frame features matched to them give pose guesses
import argparse
from pathlib import Path

import numpy as np
import torch

CROP = 896
LAYER = 18
PAIRS = 3
TRIES = 2000
INLIER = 0.06
KEEP = 3
MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"


class Backbone:
    def __init__(self):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(MODEL).cuda().eval()
        self.skip = 1 + self.model.config.num_register_tokens
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    def __call__(self, frame, box):
        H, W = frame.shape[:2]
        x0, y0, side = box
        theta = torch.tensor([[[side / W, 0, (x0 + side / 2) / W * 2 - 1], [0, side / H, (y0 + side / 2) / H * 2 - 1]]], device="cuda", dtype=torch.float32)
        image = torch.from_numpy(frame).cuda().float().permute(2, 0, 1)[None] / 255
        crop = torch.nn.functional.grid_sample(image, torch.nn.functional.affine_grid(theta, (1, 3, CROP, CROP), align_corners=False), align_corners=False)
        with torch.no_grad():
            tokens = self.model(pixel_values=(crop[0] - self.mean)[None] / self.std, output_hidden_states=True).hidden_states[LAYER][0, self.skip:]
        assert torch.isfinite(tokens).all()
        side = CROP // 16
        return torch.nn.functional.normalize(tokens, dim=-1).reshape(side, side, -1).half().cpu().numpy()


def whole_frame(frames):
    H, W = frames.shape[1:3]
    assert H == W, frames.shape
    return np.array([0.0, 0.0, W])


def cached(backbone, frames, out):
    np.save(out.with_suffix(".dino.npy"), np.stack([backbone(frame, whole_frame(frames)) for frame in frames]))


class FrameFeatures:
    def __init__(self, prefix, side):
        self.features = np.load(prefix.with_suffix(".dino.npy"), mmap_mode="r")
        self.box = np.array([0.0, 0.0, side])

    def __call__(self, t):
        return np.asarray(self.features[t], np.float32), self.box


def sampled(crop, xy):
    features, (x0, y0, side) = crop
    g = features.shape[0]
    u, v = ((xy - [x0, y0]) / side * g - 0.5).T
    u0, v0 = np.clip(np.floor(u).astype(int), 0, g - 2), np.clip(np.floor(v).astype(int), 0, g - 2)
    a, c = np.clip(u - u0, 0, 1)[:, None], np.clip(v - v0, 0, 1)[:, None]
    out = (features[v0, u0] * (1 - a) * (1 - c) + features[v0, u0 + 1] * a * (1 - c)
           + features[v0 + 1, u0] * (1 - a) * c + features[v0 + 1, u0 + 1] * a * c)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


class Memory:
    def __init__(self, count, width):
        self.sum, self.count = np.zeros((count, width), np.float32), np.zeros(count)

    def write(self, index, features):
        self.sum[index] += features
        self.count[index] += 1

    def guesses(self, shape, seen, seen_features, rng):
        known = self.count > 0
        if known.sum() < MIN_KNOWN or len(seen) < 3:
            return []
        memory = self.sum[known] / np.linalg.norm(self.sum[known], axis=1, keepdims=True)
        top = np.argsort(-(seen_features @ memory.T), 1)[:, :PAIRS]
        src, dst = shape[known][top.reshape(-1)], np.repeat(seen, PAIRS, 0)
        radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
        return ransac(src, dst, INLIER * radius, rng)


MIN_KNOWN = 16


def ransac(src, dst, inlier, rng):
    pick = rng.integers(len(src), size=(TRIES, 3))
    a, b = src[pick], dst[pick]
    a_mean, b_mean = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd((a - a_mean).transpose(0, 2, 1) @ (b - b_mean))
    flip = np.sign(np.linalg.det(U @ Vt))
    D = np.tile(np.eye(3), (TRIES, 1, 1))
    D[:, 2, 2] = flip
    R = (U @ D @ Vt).transpose(0, 2, 1)
    shift = b_mean[:, 0] - (R @ a_mean[:, 0, :, None])[..., 0]
    count = ((((src @ R.transpose(0, 2, 1)) + shift[:, None] - dst) ** 2).sum(2) < inlier ** 2).sum(1)
    out = []
    for k in np.argsort(-count)[: KEEP * 20]:
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R[k], shift[k]
        if all(np.linalg.norm(pose[:3, 3] - o[:3, 3]) > inlier or np.abs(pose[:3, :3] - o[:3, :3]).max() > 0.2 for o in out):
            out.append(pose)
        if len(out) == KEEP:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=("val", "movi"), required=True)
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--data", type=Path, default=Path.home() / "data")
    p.add_argument("--cache", type=Path, default=Path.home() / "scratch/cache/kubric_frames384")
    args = p.parse_args()
    backbone = Backbone()
    if args.set == "val":
        from genpoint3d.data.clips import load, split
        for path in split(args.data, "val")[: args.clips]:
            clip, _ = load(path, "true", "tracking")
            if not (args.cache / f"{clip.name}.dino.npy").exists():
                cached(backbone, clip.frames, args.cache / clip.name)
            print(clip.name, flush=True)
    else:
        from genpoint3d.model.fourd.data import MOVI, movi_clips
        for name in movi_clips()[: args.clips]:
            if not (MOVI / f"{name}.dino.npy").exists():
                cached(backbone, np.load(MOVI / f"{name}.npy"), MOVI / name)
            print(name, flush=True)


if __name__ == "__main__":
    main()
