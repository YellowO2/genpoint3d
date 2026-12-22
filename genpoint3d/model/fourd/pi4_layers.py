# box: Pi4 extended (its decoder, depth and camera heads trained with the layers head: every surface behind each pixel, each real or not)
import argparse
import importlib
import sys
import types
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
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
STEPS = 16
WINDOW = 8
STEP = 0.1
PI4 = Path.home() / "src/Pi4/pi4/models"
for package, folder in [("pi4_parts", PI4), ("pi4_parts.heads", PI4 / "heads")]:
    sys.modules[package] = types.ModuleType(package); sys.modules[package].__path__ = [str(folder)]
BLOCKS = importlib.import_module("pi4_parts.layers")
CAMERA = importlib.import_module("pi4_parts.heads.camera")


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


def part(weights, prefix):
    return {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}


class Pi4Extended(nn.Module):
    def __init__(self):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        for name in ["frame_block", "global_block", "readout"]:
            block = BLOCKS.Block(1024, 16, normalize=True, scaled=True)
            block.load_state_dict(part(weights, f"geometry_decoder.{name}."))
            setattr(self, name, block)
        for name in ["frame_gates", "global_gates"]:
            self.register_buffer(name, torch.stack([time_gates(weights, f"geometry_decoder.{name}", step) for step in range(STEPS)]))
        self.camera = CAMERA.CameraHead()
        self.camera.load_state_dict(part(weights, "camera_head."))
        self.depth = BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3)
        self.depth.load_state_dict(part(weights, "point_head.points."))
        self.layers = BLOCKS.ConvPyramid((512, 256, 128, 64, 32), 3)
        self.layers.load_state_dict(part(weights, "point_head.points."))
        self.layers.output = nn.Conv2d(32, 2 * BEHIND, 1)
        nn.init.zeros_(self.layers.output.weight); nn.init.zeros_(self.layers.output.bias)
        self.owned = nn.Linear(1024, 1024)
        nn.init.zeros_(self.owned.weight); nn.init.zeros_(self.owned.bias)

    def geometry(self, start, positions):
        T, N, C = start.shape
        features = start.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(STEPS):
                features = checkpoint(self.frame_block, features.reshape(T, N, C), positions, None, self.frame_gates[step], use_reentrant=False)
                features = checkpoint(self.global_block, features.reshape(1, T * N, C), None, None, self.global_gates[step], use_reentrant=False)
            return self.readout(features.reshape(T, N, C), positions).float()

    def forward(self, start, ts, seen):
        positions = BLOCKS.patch_positions(len(start), GRID, GRID, start.device)
        geometry = self.geometry(start, positions)
        poses = self.camera(geometry, positions)
        pyramid = BLOCKS.feature_pyramid(geometry[ts, 5:], SIZE, SIZE, 5)
        return self.depth(pyramid)[0][:, 2], poses, *self.backs(pyramid, seen)

    def with_owner(self, tokens, owners, window_tokens, window_owners):
        ids = torch.arange(int(window_owners.max()) + 1, device=tokens.device)
        member = (window_owners.reshape(-1)[:, None] == ids).float()
        queries = (member.T @ window_tokens.reshape(-1, tokens.shape[-1])) / member.sum(0).clamp(min=1)[:, None]
        queries[0] = 0
        return tokens + self.owned(queries[owners])

    def backs(self, pyramid, seen):
        made = self.layers(pyramid)[0].permute(0, 2, 3, 1)
        return seen[..., None] * (1 + STEP * made[..., :BEHIND].clamp(max=5).exp().cumsum(-1)), made[..., BEHIND:]


class Frames:
    def __init__(self, name, saved=False):
        self.name, self.folder, self.saved = name, folder_of(name), saved
        self.frames = len(np.load(self.folder / f"{name}.labels384.npy", mmap_mode="r"))
        self.movi = name.startswith("f")

    def batch(self, window, ts):
        saved = np.load(self.folder / f"{self.name}.layers384.npz")
        unit = np.r_[np.nan, saved["sizes"]][np.load(self.folder / f"{self.name}.labels384.npy", mmap_mode="r")[ts]].astype(np.float32)
        start = np.load(self.folder / f"{self.name}.pi4geometry384.npy", mmap_mode="r")[ts].reshape(len(ts), GRID * GRID, -1) if self.saved else np.load(self.folder / f"{self.name}.pi4enc384.npy", mmap_mode="r")[window]
        z, count = np.stack([saved[f"z{t}"] for t in ts]), np.stack([saved[f"count{t}"] for t in ts])
        owners = np.load(self.folder / f"{self.name}.labels384.npy", mmap_mode="r")[:, SIZE // GRID // 2::SIZE // GRID, SIZE // GRID // 2::SIZE // GRID]
        b = {"start": start, "z": z.astype(np.float32), "count": count.astype(np.int64), "unit": unit, "owners": owners[ts].reshape(len(ts), -1).astype(np.int64), "window_owners": owners[window].reshape(len(window), -1).astype(np.int64)}
        if self.saved:
            b["window_tokens"] = np.load(self.folder / f"{self.name}.pi4geometry384.npy", mmap_mode="r")[window].reshape(len(window), GRID * GRID, -1)
        if self.movi and not self.saved:
            b["depth"] = np.load(self.folder / f"{self.name}.depth384.npy", mmap_mode="r")[ts].astype(np.float32)
            b["world_to_camera"] = np.load(self.folder / f"{self.name}.camera.npz")["extrinsics"][window].astype(np.float32)
        return {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in b.items()}


def windows(frames):
    return np.array_split(np.arange(frames.frames), frames.frames // WINDOW)


def depth_and_camera_errors(log_depth, poses, b):
    valid = b["depth"] > 0
    log_ratio = log_depth[valid] - b["depth"][valid].log()
    shift = log_ratio.median()
    depth_error = (log_ratio - shift).abs().mean()
    true = torch.linalg.inv(b["world_to_camera"])
    made_moves = (torch.linalg.inv(poses)[:, None] @ poses[None]).flatten(0, 1)
    true_moves = (torch.linalg.inv(true)[:, None] @ true[None]).flatten(0, 1)
    turn = made_moves[:, :3, :3].transpose(-1, -2) @ true_moves[:, :3, :3]
    turn_error = ((turn.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6).acos().mean()
    move_error = (made_moves[:, :3, 3] * (-shift.detach()).exp() - true_moves[:, :3, 3]).norm(dim=-1).mean() / b["depth"][valid].median()
    return depth_error, turn_error, move_error


def compared(model, frames, window, ts, b=None):
    b = frames.batch(window, ts) if b is None else b
    if frames.saved:
        tokens = model.with_owner(b["start"].float(), b["owners"], b["window_tokens"].float(), b["window_owners"])
        behind, logits = model.backs(BLOCKS.feature_pyramid(tokens, SIZE, SIZE, 5), b["z"][..., 0])
    else:
        log_depth, poses, behind, logits = model(b["start"], torch.as_tensor(np.searchsorted(window, ts), device=b["z"].device), b["z"][..., 0])
    on = (b["count"] >= 1) & b["unit"].isfinite()
    real = torch.arange(1, LAYERS, device=b["z"].device) < b["count"][..., None]
    error = (behind - b["z"][..., 1:]).abs() / b["unit"].nan_to_num(1)[..., None]
    geometry = depth_and_camera_errors(log_depth, poses, b) if frames.movi and not frames.saved else None
    return error, logits, real, on, geometry, behind


def losses(model, frames, window, ts, b=None):
    error, logits, real, on, geometry, _ = compared(model, frames, window, ts, b)
    return (error[real & on[..., None]].mean(), F.binary_cross_entropy_with_logits(logits[on], real[on].float()), *(geometry or ()))


def measured(model, clips):
    model.eval()
    errors, buckets, right, geometry = [], {"under 20 px": [], "20-60 px": [], "over 60 px": []}, [], []
    with torch.no_grad():
        for frames in clips:
            for ts in windows(frames):
                error, logits, real, on, kept, _ = compared(model, frames, ts, ts)
                if kept is not None:
                    geometry.append([g.item() for g in kept])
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
    return float(np.mean(errors)), float(np.mean(right)), {k: (float(np.mean(v)) if v else float("nan"), len(v)) for k, v in buckets.items()}, np.mean(geometry, 0) if geometry else None


def shown(tag, scores):
    error, right, buckets, geometry = scores
    line = f"{tag} back error {error:.3f} object sizes, real-or-not right {right:.3f}; by object side " + ", ".join(f"{k} {e:.3f} ({n})" for k, (e, n) in buckets.items())
    if geometry is not None:
        line += f"; depth error {geometry[0]:.4f} (log, one scale), camera turn {np.degrees(geometry[1]):.2f} deg, move {geometry[2]:.4f} (of median depth)"
    return line


def train(args):
    clips = [Frames(n, args.saved) for n in args.clips]
    val = [Frames(n, args.saved) for n in args.val]
    kept = [] if args.saved else [Frames(n) for n in args.kept]
    model = Pi4Extended().cuda()
    if args.init:
        missing = model.load_state_dict(torch.load(args.init, map_location="cuda"), strict=False)
        assert not missing.unexpected_keys and all(k.startswith("owned.") for k in missing.missing_keys), missing
    new = [model.layers, model.owned]
    pretrained = [p for n, p in model.named_parameters() if not n.startswith(("layers.", "owned."))]
    for p in pretrained:
        p.requires_grad_(args.pretrained_share > 0 and not args.saved)
    optimiser = torch.optim.AdamW([{"params": pretrained, "lr": args.lr * args.pretrained_share}, {"params": [p for m in new for p in m.parameters()], "lr": args.lr}], weight_decay=0.05)
    warmup = max(1, args.steps // 20)
    def rate(start):
        return lambda step: 0.0 if step < start else min(1.0, (step - start + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * (step - start) / (args.steps - start)))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, [rate(args.head_first), rate(0)])
    modules = [[model.frame_block, model.global_block, model.readout], [model.camera], [model.depth], new]
    args.out.mkdir(parents=True, exist_ok=True)
    rng, recent = np.random.default_rng(0), []
    loader = ThreadPoolExecutor(8)
    print(len(clips), "train clips,", len(val), "val clips,", len(kept), "clips kept out for depth and camera", flush=True)
    print(shown("step 0 val", measured(model, val)), flush=True)
    if kept:
        print(shown("step 0 kept", measured(model, kept)), flush=True)
    for step in range(1, args.steps + 1):
        optimiser.zero_grad(); summed = []
        draws = []
        for _ in range(args.clips_per_step):
            frames = clips[rng.integers(len(clips))]
            start = rng.integers(frames.frames - WINDOW + 1)
            window = np.arange(start, start + WINDOW)
            draws.append((frames, window, np.sort(rng.choice(window, args.frames, replace=False))))
        for (frames, window, ts), b in zip(draws, loader.map(lambda d: d[0].batch(d[1], d[2]), draws)):
            terms = losses(model, frames, window, ts, b)
            (sum(terms) / args.clips_per_step).backward(); summed.append([t.item() for t in terms])
        for group in modules:
            nn.utils.clip_grad_norm_([p for m in group for p in m.parameters()], 1.0)
        optimiser.step(); schedule.step()
        recent.append(np.mean(summed, 0))
        if step % 50 == 0:
            mean = np.mean(recent, 0); recent = []
            print(f"step {step} loss " + " ".join(f"{name} {value:.4f}" for name, value in zip(("back", "real", "depth", "turn (rad)", "move"), mean)) + f" ({torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
        if step % args.every == 0:
            torch.save(model.state_dict(), args.out / "saving.pt"); (args.out / "saving.pt").replace(args.out / "pi4_extended.pt")
            print(shown(f"step {step} train", measured(model, clips[:len(val)])), flush=True)
            print(shown(f"step {step} val", measured(model, val)), flush=True)
            if kept:
                print(shown(f"step {step} kept", measured(model, kept)), flush=True)


def predicted(args):
    model = Pi4Extended().cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = sorted(p.stem for p in args.items.glob("*.npz"))
    for name in sorted({w.rsplit("_", 2)[0] for w in wanted}):
        frames = Frames(name, args.saved)
        with torch.no_grad():
            made = []
            for ts in windows(frames):
                _, logits, _, _, _, behind = compared(model, frames, ts, ts)
                z = frames.batch(ts, ts)["z"]
                count = (logits > 0).float().cumprod(-1).sum(-1)
                made.append((torch.cat([z[..., :1], behind], -1), torch.where(z[..., 0] > 0, 1 + count, 0)))
            z = torch.cat([m[0] for m in made]).cpu().numpy(); count = torch.cat([m[1] for m in made]).cpu().numpy().astype(np.uint8)
        for w in (w for w in wanted if w.rsplit("_", 2)[0] == name):
            f = int(w.rsplit("_", 1)[1])
            np.savez_compressed(args.out / f"{w}.npz", z=z[f].astype(np.float32), count=count[f])
        print(name, flush=True)


def geometry_tokens(args):
    model = Pi4Extended().cuda().eval()
    names = [p.name.split(".")[0] for p in sorted(MOVI.glob("*.pi4enc384.npy"))]
    for name in [n for n in names if not (MOVI / f"{n}.pi4geometry384.npy").exists()][:args.count]:
        start = torch.from_numpy(np.load(MOVI / f"{name}.pi4enc384.npy")).cuda()
        with torch.no_grad():
            made = model.geometry(start, BLOCKS.patch_positions(len(start), GRID, GRID, start.device))[:, 5:]
        np.save(MOVI / f"{name}.pi4geometry384.npy", made.reshape(len(start), GRID, GRID, -1).half().cpu().numpy())
        print(name, flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("targets"); m.add_argument("--data", required=True); m.add_argument("--clips", nargs="+", required=True); m.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("train"); t.add_argument("--clips", nargs="+", required=True); t.add_argument("--val", nargs="+", required=True)
    t.add_argument("--steps", type=int, default=2000); t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--frames", type=int, default=4); t.add_argument("--pretrained-share", type=float, default=0.1); t.add_argument("--head-first", type=int, default=500, help="steps the new head trains alone before Pi4's parts join"); t.add_argument("--kept", nargs="+", default=[])
    t.add_argument("--clips-per-step", type=int, default=1); t.add_argument("--saved", action="store_true", help="Pi4 frozen: the layers head alone, on Pi4's saved geometry tokens over the whole clip")
    t.add_argument("--every", type=int, default=250); t.add_argument("--init", type=Path); t.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("geometry"); g.add_argument("--count", type=int)
    r = sub.add_parser("predict"); r.add_argument("--items", type=Path, required=True); r.add_argument("--weights", type=Path, required=True); r.add_argument("--out", type=Path, required=True); r.add_argument("--saved", action="store_true")
    args = p.parse_args()
    if args.command == "targets":
        with multiprocessing.Pool(args.workers) as pool:
            list(pool.imap_unordered(made_targets, [(n, args.data) for n in args.clips]))
    else:
        {"train": train, "predict": predicted, "geometry": geometry_tokens}[args.command](args)


if __name__ == "__main__":
    main()
