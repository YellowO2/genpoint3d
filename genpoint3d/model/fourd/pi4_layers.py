# box: Pi4 extended, the layers head (every surface behind each pixel, each real or not)
import argparse
import importlib.util
import multiprocessing
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from genpoint3d.model.fourd.build import Clip, COLOURED, placed
from genpoint3d.model.fourd.data import KUBRIC_VAL, MOVI

LAYERS = 5
SIZE = 384
BEHIND = LAYERS - 1
GRID = 24
TRAINED_STEPS = range(12, 16)
WINDOW = 8
STEP = 0.1
SPEC = importlib.util.spec_from_file_location("pi4_layers_blocks", Path.home() / "src/Pi4/pi4/models/layers.py")
BLOCKS = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(BLOCKS)


def frame_pixels(c, f, size=SIZE):
    H, W = np.asarray(c.depth[f]).shape
    v, u = np.mgrid[0:size, 0:size]
    return (u + 0.5) * W / size, (v + 0.5) * H / size


def rays(c, f, x, y):
    K = c.K[f]
    return np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1)


def true_crossings(c, bodies, f, directions):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    for b in bodies:
        local_v, faces = placed(np.load(COLOURED / f"{c.assets[b]}.npz"), c, b)
        cam_v = (np.c_[local_v, np.ones(len(local_v))] @ c.in_cam[b, f].T)[:, :3]
        scene.add_triangles(o3d.core.Tensor(cam_v.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    flat = directions.reshape(-1, 3)
    hits = scene.list_intersections(o3d.core.Tensor(np.c_[np.zeros_like(flat), flat].astype(np.float32)))
    ray, t = hits["ray_ids"].numpy(), hits["t_hit"].numpy()
    order = np.lexsort((t, ray)); ray, t = ray[order], t[order]
    keep = np.ones(len(ray), bool)
    keep[1:] = (ray[1:] != ray[:-1]) | (np.diff(t) > 1e-4)
    ray, t = ray[keep], t[keep]
    rank = np.arange(len(ray)) - np.searchsorted(ray, ray)
    z = np.zeros((len(flat), LAYERS), np.float32)
    first = rank < LAYERS
    z[ray[first], rank[first]] = t[first]
    shape = directions.shape[:-1]
    return z.reshape(*shape, LAYERS), np.minimum(np.bincount(ray, minlength=len(flat)), LAYERS).reshape(shape)


def folder_of(name):
    return MOVI if name.startswith("f") else KUBRIC_VAL


def body_size(c, b):
    vertices, _ = placed(np.load(COLOURED / f"{c.assets[b]}.npz"), c, b)
    return np.linalg.norm(vertices.max(0) - vertices.min(0))


def saved_targets(out, zs, counts, sizes):
    frames = {f"z{f}": z.astype(np.float16) for f, z in enumerate(zs)} | {f"count{f}": count.astype(np.uint8) for f, count in enumerate(counts)}
    np.savez_compressed(out, sizes=np.asarray(sizes, np.float32), **frames)


def own_crossings(c, f, labels):
    directions = rays(c, f, *frame_pixels(c, f, SIZE))
    z, count = np.zeros((SIZE, SIZE, LAYERS), np.float32), np.zeros((SIZE, SIZE), np.int64)
    for label in np.unique(labels[labels > 0]):
        mine = labels == label
        z[mine], count[mine] = true_crossings(c, [label - 1], f, directions[mine])
    return z, count


def made_targets(job):
    name, data = job
    out = folder_of(name) / f"{name}.layers384.npz"
    if out.exists():
        return name
    c = Clip(name, data)
    labels = np.load(folder_of(name) / f"{name}.labels384.npy")
    zs, counts = zip(*[own_crossings(c, f, labels[f]) for f in range(len(c.K))])
    saved_targets(out, zs, counts, [body_size(c, b) for b in range(len(c.assets))])
    print(name, flush=True)
    return name


def time_gates(weights, prefix, step):
    hidden = F.silu(weights[f"{prefix}.encoding"][step] @ weights[f"{prefix}.proj.0.weight"].T + weights[f"{prefix}.proj.0.bias"])
    return (hidden @ weights[f"{prefix}.proj.2.weight"].T + weights[f"{prefix}.proj.2.bias"] + 1).reshape(3, 1, 1, 1024)


class LayersHead(nn.Module):
    def __init__(self):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        for name in ["frame_block", "global_block", "readout"]:
            block = BLOCKS.Block(1024, 16, normalize=True, scaled=True)
            block.load_state_dict({k.removeprefix(f"geometry_decoder.{name}."): v for k, v in weights.items() if k.startswith(f"geometry_decoder.{name}.")})
            setattr(self, name, block)
        for name in ["frame_gates", "global_gates"]:
            self.register_buffer(name, torch.stack([time_gates(weights, f"geometry_decoder.{name}", step) for step in TRAINED_STEPS]))
        self.points = BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3)
        self.points.load_state_dict({k.removeprefix("point_head.points."): v for k, v in weights.items() if k.startswith("point_head.points.")})
        self.points.output = nn.Conv2d(32, 2 * BEHIND, 1)
        nn.init.zeros_(self.points.output.weight); nn.init.zeros_(self.points.output.bias)

    def geometry(self, mid, ts):
        T, N, C = mid.shape
        positions = BLOCKS.patch_positions(T, GRID, GRID, mid.device)
        features = mid.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(len(TRAINED_STEPS)):
                features = checkpoint(self.frame_block, features.reshape(T, N, C), positions, None, self.frame_gates[k], use_reentrant=False)
                features = checkpoint(self.global_block, features.reshape(1, T * N, C), None, None, self.global_gates[k], use_reentrant=False)
            return self.readout(features.reshape(T, N, C)[ts], positions[ts])[:, 5:].float()

    def forward(self, mid, ts, seen):
        tokens = self.geometry(mid, ts)
        made, _ = self.points(BLOCKS.feature_pyramid(tokens, SIZE, SIZE, 5))
        made = made.permute(0, 2, 3, 1)
        depth = seen[..., None] * (1 + STEP * made[..., :BEHIND].clamp(max=5).exp().cumsum(-1))
        return depth, made[..., BEHIND:]


class Frames:
    def __init__(self, name):
        self.name, self.folder = name, folder_of(name)
        self.frames = len(np.load(self.folder / f"{name}.labels384.npy", mmap_mode="r"))

    def batch(self, window, ts):
        saved = np.load(self.folder / f"{self.name}.layers384.npz")
        unit = np.r_[np.nan, saved["sizes"]][np.load(self.folder / f"{self.name}.labels384.npy", mmap_mode="r")[ts]].astype(np.float32)
        mid = np.load(self.folder / f"{self.name}.pi4mid384.npy", mmap_mode="r")[window]
        z, count = np.stack([saved[f"z{t}"] for t in ts]), np.stack([saved[f"count{t}"] for t in ts])
        return (torch.from_numpy(mid).cuda(), torch.from_numpy(z.astype(np.float32)).cuda(),
                torch.from_numpy(count).cuda().long(), torch.from_numpy(unit).cuda())


def windows(frames):
    return np.array_split(np.arange(frames.frames), frames.frames // WINDOW)


def compared(model, frames, window, ts):
    mid, z, count, unit = frames.batch(window, ts)
    depth, logits = model(mid, torch.as_tensor(np.searchsorted(window, ts), device=mid.device), z[..., 0])
    on = (count >= 1) & unit.isfinite()
    real = torch.arange(1, LAYERS, device=z.device) < count[..., None]
    error = (depth - z[..., 1:]).abs() / unit.nan_to_num(1)[..., None]
    return error, logits, real, on


def losses(model, frames, window, ts):
    error, logits, real, on = compared(model, frames, window, ts)
    return error[real & on[..., None]].mean(), F.binary_cross_entropy_with_logits(logits[on], real[on].float())


def measured(model, clips):
    model.eval()
    errors, buckets, right = [], {"under 20 px": [], "20-60 px": [], "over 60 px": []}, []
    with torch.no_grad():
        for frames in clips:
            for ts in windows(frames):
                error, logits, real, on = compared(model, frames, ts, ts)
                behind = real & on[..., None]
                errors.append(error[behind].mean().item())
                right.append(((logits > 0) == real)[on].float().mean().item())
                labels = torch.from_numpy(np.load(folder_of(frames.name) / f"{frames.name}.labels384.npy")[ts]).cuda()
                for b in labels.unique()[1:]:
                    mine = behind & (labels == b)[..., None]
                    if mine.any():
                        side = (labels == b).sum((1, 2)).float().sqrt().mean().item()
                        buckets["under 20 px" if side < 20 else "20-60 px" if side < 60 else "over 60 px"].append(error[mine].mean().item())
    model.train()
    return float(np.mean(errors)), float(np.mean(right)), {k: (float(np.mean(v)) if v else float("nan"), len(v)) for k, v in buckets.items()}


def shown(tag, scores):
    error, right, buckets = scores
    return f"{tag} back error {error:.3f} object sizes, real-or-not right {right:.3f}; by object side " + ", ".join(f"{k} {e:.3f} ({n})" for k, (e, n) in buckets.items())


def train(args):
    clips = [Frames(n) for n in args.clips]
    val = [Frames(n) for n in args.val]
    model = LayersHead().cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda"))
    trunk = [p for n, p in model.named_parameters() if not n.startswith("points.")]
    optimiser = torch.optim.AdamW([{"params": trunk}, {"params": model.points.parameters()}], lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [args.lr * args.trunk_share, args.lr], total_steps=args.steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    rng, recent = np.random.default_rng(0), []
    print(len(clips), "train clips,", len(val), "val clips", flush=True)
    print(shown("step 0 val", measured(model, val)), flush=True)
    for step in range(1, args.steps + 1):
        frames = clips[rng.integers(len(clips))]
        start = rng.integers(frames.frames - WINDOW + 1)
        window = np.arange(start, start + WINDOW)
        depth_error, real_error = losses(model, frames, window, np.sort(rng.choice(window, args.frames, replace=False)))
        optimiser.zero_grad(); (depth_error + real_error).backward(); optimiser.step(); schedule.step()
        recent.append((depth_error.item(), real_error.item()))
        if step % args.every == 0:
            d, r = np.mean(recent, 0); recent = []
            print(f"step {step} loss back {d:.3f} real {r:.3f} ({torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
            print(shown(f"step {step} train", measured(model, clips[:len(val)])), flush=True)
            print(shown(f"step {step} val", measured(model, val)), flush=True)
            torch.save(model.state_dict(), args.out / "layers_head.pt")


def predicted(args):
    model = LayersHead().cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = sorted(p.stem for p in args.items.glob("*.npz"))
    for name in sorted({w.rsplit("_", 2)[0] for w in wanted}):
        frames = Frames(name)
        with torch.no_grad():
            made = []
            for ts in windows(frames):
                mid, z, _, _ = frames.batch(ts, ts)
                depth, logits = model(mid, torch.arange(len(ts), device=mid.device), z[..., 0])
                behind = (logits > 0).float().cumprod(-1).sum(-1)
                made.append((torch.cat([z[..., :1], depth], -1), torch.where(z[..., 0] > 0, 1 + behind, 0)))
            z = torch.cat([m[0] for m in made]).cpu().numpy(); count = torch.cat([m[1] for m in made]).cpu().numpy().astype(np.uint8)
        for w in (w for w in wanted if w.rsplit("_", 2)[0] == name):
            f = int(w.rsplit("_", 1)[1])
            np.savez_compressed(args.out / f"{w}.npz", z=z[f].astype(np.float32), count=count[f])
        print(name, flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("targets"); m.add_argument("--data", required=True); m.add_argument("--clips", nargs="+", required=True); m.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("train"); t.add_argument("--clips", nargs="+", required=True); t.add_argument("--val", nargs="+", required=True)
    t.add_argument("--steps", type=int, default=2000); t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--frames", type=int, default=4); t.add_argument("--trunk-share", type=float, default=0.1)
    t.add_argument("--every", type=int, default=250); t.add_argument("--init", type=Path); t.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("predict"); r.add_argument("--items", type=Path, required=True); r.add_argument("--weights", type=Path, required=True); r.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "targets":
        with multiprocessing.Pool(args.workers) as pool:
            list(pool.imap_unordered(made_targets, [(n, args.data) for n in args.clips]))
    else:
        {"train": train, "predict": predicted}[args.command](args)


if __name__ == "__main__":
    main()
