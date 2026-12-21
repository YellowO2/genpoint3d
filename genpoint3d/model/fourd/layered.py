# box: build (each frame: every surface along each pixel's ray, LaRI's network; the frames voted into the cells)
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from genpoint3d.model.fourd.build import Clip, Targets, objects, made_keys, prefix, depth_field, skinned, placed, FINE, COLOURED

LARI = Path.home() / "src/lari"
LAYERS = 5
SIDE = 512
STEPS_ALONG = 24
CELLS = 64
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CENTRES = (np.stack(np.meshgrid(*[np.arange(CELLS)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / CELLS - 0.5


def crop_pixels(top, left, side):
    v, u = np.mgrid[0:SIDE, 0:SIDE]
    return left + (u + 0.5) * side / SIDE, top + (v + 0.5) * side / SIDE


def frame_pixels(c, f, size=384):
    H, W = np.asarray(c.depth[f]).shape
    v, u = np.mgrid[0:size, 0:size]
    return (u + 0.5) * W / size, (v + 0.5) * H / size


def visible(c, b, f, x, y):
    depth = np.asarray(c.depth[f], np.float64); H, W = depth.shape
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    xi, yi = x.astype(int).clip(0, W - 1), y.astype(int).clip(0, H - 1)
    mine = c.inner[f] == b + 1
    return inside & mine[yi * mine.shape[0] // H, xi * mine.shape[1] // W], depth[yi, xi]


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
    keep = np.r_[True, (ray[1:] != ray[:-1]) | (np.diff(t) > 1e-4)]
    ray, t = ray[keep], t[keep]
    rank = np.arange(len(ray)) - np.searchsorted(ray, ray)
    z = np.zeros((len(flat), LAYERS), np.float32)
    first = rank < LAYERS
    z[ray[first], rank[first]] = t[first]
    shape = directions.shape[:-1]
    return z.reshape(*shape, LAYERS), np.minimum(np.bincount(ray, minlength=len(flat)), LAYERS).reshape(shape)


def crops(c, b, per_body, margin):
    frames = prefix(c, b, 24)
    H, W = c.rgb.shape[1:3]
    for f in [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, per_body).round().astype(int))]:
        m = np.array(Image.fromarray((c.inner[f] == b + 1).astype(np.uint8)).resize((W, H), Image.NEAREST)).astype(bool)
        if m.sum() < 16:
            continue
        ys, xs = np.nonzero(m)
        side = int(max(np.ptp(ys), np.ptp(xs)) * margin) + 4
        top, left = (ys.min() + ys.max()) // 2 - side // 2, (xs.min() + xs.max()) // 2 - side // 2
        pad = np.zeros((H + 2 * side, W + 2 * side, 3), np.uint8); pad[side:side + H, side:side + W] = np.where(m[..., None], np.asarray(c.rgb[f]), 0)
        yield f, np.asarray(Image.fromarray(pad[top + side: top + 2 * side, left + side: left + 2 * side]).resize((SIDE, SIDE), Image.BILINEAR)), (top, left, side)


def clip_items(job):
    clip_name, bodies, data, out, per_body, margin = job
    c = Clip(clip_name, data)
    for b in bodies:
        for f, rgb, box in crops(c, b, per_body, margin):
            x, y = crop_pixels(*box)
            seen, depth = visible(c, b, f, x, y)
            z, count = true_crossings(c, [b], f, rays(c, f, x, y))
            seen &= count > 0
            if seen.sum() < 16:
                continue
            scale = np.median(depth[seen])
            np.savez_compressed(out / f"{clip_name}_{b}_{f:03d}.npz", rgb=rgb, depth=np.where(seen, depth / scale, 0).astype(np.float16), seen=seen,
                                z=(z / scale).astype(np.float16), count=count.astype(np.uint8), scale=scale, width=box[2] / c.K[f][0, 0], box=np.array(box))
    return clip_name


def made_items(args):
    from multiprocessing import get_context
    from genpoint3d.model.fourd.build import val_clips, movi_clips
    args.out.mkdir(parents=True, exist_ok=True)
    held_out = val_clips(args.data)
    if args.split == "val":
        pairs = objects(held_out, made_keys("true"), "true")
    else:
        pairs = objects([Clip(n, args.data) for n in movi_clips()], made_keys("true"), "true", {a for c in held_out for a in c.assets})
    if args.clips:
        pairs = [(c, b) for c, b in pairs if c.name in args.clips]
    bodies = {}
    for c, b in pairs:
        bodies.setdefault(c.name, []).append(b)
    jobs = [(name, bs, args.data, args.out, args.per_body, args.margin) for name, bs in bodies.items()]
    print(len(pairs), "bodies in", len(jobs), "clips", flush=True)
    with get_context("spawn").Pool(args.workers) as pool:
        for i, name in enumerate(pool.imap_unordered(clip_items, jobs)):
            print(i + 1, "of", len(jobs), name, flush=True)


class Given(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.conv = nn.Conv2d(2, inner.proj.out_channels, 14, 14)
        nn.init.zeros_(self.conv.weight); nn.init.zeros_(self.conv.bias)
        self.given = None

    def forward(self, x):
        given = F.interpolate(self.given, x.shape[-2:], mode="nearest")
        return self.inner(x) + self.conv(given).flatten(2).transpose(1, 2)


class Layered(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(LARI))
        from huggingface_hub import hf_hub_download
        from src.lari.model.lari_model import LaRIModel
        self.lari = LaRIModel(use_pretrained=None, num_output_layer=LAYERS, head_type="point", remap_output="linear")
        saved = torch.load(hf_hub_download("ruili3/LaRI", "lari_obj_16k_pointmap.pth"), map_location="cpu", weights_only=False)
        missing, unexpected = self.lari.load_state_dict(saved.get("model", saved), strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.lari.backbone.patch_embed = Given(self.lari.backbone.patch_embed)
        self.lari.enable_backbone_gradient_checkpointing()

    def forward(self, rgb, depth, seen, width):
        self.lari.backbone.patch_embed.given = torch.stack([depth, seen], 1)
        raw = self.lari((rgb.permute(0, 3, 1, 2) / 255 - MEAN.to(rgb.device)) / STD.to(rgb.device), mixed_precision=True)["pts3d"].float()
        return depth[..., None] + width[:, None, None, None] * raw[..., 2], raw[..., 0]


def batch(items, device="cuda"):
    stacked = {k: torch.from_numpy(np.stack([i[k] for i in items])).to(device) for k in ["rgb", "depth", "seen", "z", "count", "width"]}
    for k in ["depth", "z", "seen", "width"]:
        stacked[k] = stacked[k].float()
    return stacked


def losses(model, b):
    z, valid = model(b["rgb"], b["depth"], b["seen"], b["width"])
    has = (torch.arange(LAYERS, device=z.device) < b["count"][..., None].long()).float()
    seen = b["seen"][..., None]
    depth_error = ((z - b["z"]).abs() / b["width"][:, None, None, None] * has * seen).sum() / (has * seen).sum()
    valid_error = (F.binary_cross_entropy_with_logits(valid, has, reduction="none") * seen).sum() / (seen.sum() * LAYERS)
    return depth_error, valid_error


def back_error(model, val):
    model.eval()
    errors = []
    with torch.no_grad():
        for p in val:
            item = batch([np.load(p)])
            z, valid = model(item["rgb"], item["depth"], item["seen"], item["width"])
            behind = (torch.arange(LAYERS, device=z.device) >= 1) & (torch.arange(LAYERS, device=z.device) < item["count"][..., None].long()) & item["seen"][..., None].bool()
            errors.append(((z - item["z"]).abs() / item["width"])[behind].mean().item())
    model.train()
    return float(np.mean(errors))


def train(args):
    names = sorted(args.items.glob("*.npz"))
    val = sorted(args.val.glob("*.npz"))[::max(1, len(list(args.val.glob("*.npz"))) // 100)]
    model = Layered().cuda()
    trained = [p for n, p in model.named_parameters() if not any(n.startswith(f"lari.backbone.blocks.{i}.") for i in range(args.frozen_blocks))]
    optimiser = torch.optim.AdamW(trained, lr=args.lr)
    rng, recent = np.random.default_rng(0), []
    print(f"step 0 val back-surface error (crop widths) {back_error(model, val):.4f} on {len(val)} crops", flush=True)
    for step in range(1, args.steps + 1):
        depth_error, valid_error = losses(model, batch([np.load(names[i]) for i in rng.choice(len(names), args.batch)]))
        optimiser.zero_grad(); (depth_error + valid_error).backward(); optimiser.step()
        recent.append((depth_error.item(), valid_error.item()))
        if step % args.every == 0:
            depth_mean, valid_mean = np.mean(recent, 0); recent = []
            print(f"step {step} depth error (crop widths) {depth_mean:.4f} valid error {valid_mean:.4f}, mean of the last {args.every} ({torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
        if step % args.val_every == 0:
            print(f"step {step} val back-surface error (crop widths) {back_error(model, val):.4f} on {len(val)} crops", flush=True)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out / "layered.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "layered.pt")


def predicted(args):
    model = Layered().cuda().eval()
    model.load_state_dict(torch.load(args.weights, map_location="cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for p in sorted(args.items.glob("*.npz")):
            item = dict(np.load(p))
            z, valid = model(*[batch([item])[k] for k in ["rgb", "depth", "seen", "width"]])
            count = (valid[0] > 0).float().cumprod(-1).sum(-1)
            np.savez_compressed(args.out / p.name, z=(z[0] * float(item["scale"])).cpu().numpy().astype(np.float32), count=count.cpu().numpy().astype(np.uint8))


def segments(z, count):
    pairs = [(z[..., 2 * k], z[..., 2 * k + 1], count >= 2 * k + 2) for k in range(LAYERS // 2)]
    return [(near[ok], far[ok], ok) for near, far, ok in pairs]


def fused_shapes(args):
    (args.out / "decoded").mkdir(parents=True, exist_ok=True)
    clips = {}
    for n in sorted({p.stem.rsplit("_", 1)[0] for p in args.layers.glob("*.npz")}):
        clip_name, b = n.rsplit("_", 1); b = int(b)
        c = clips.setdefault(clip_name, Clip(clip_name, args.data))
        box = Targets("true", objects([c], made_keys("true"), "true")).box(c, b)
        centre, rotation, scale = box
        local_cells = (CENTRES / scale @ rotation.T + centre) * c.scales[b] @ c.turns[b].T
        inside, covered = np.zeros(CELLS ** 3), np.zeros(CELLS ** 3)
        for p in sorted(args.layers.glob(f"{n}_*.npz")):
            f = int(p.stem.rsplit("_", 1)[1])
            x, y = crop_pixels(*np.load(args.items / p.name)["box"]) if args.items else frame_pixels(c, f)
            seen, _ = visible(c, b, f, x, y)
            layers = np.load(p)
            directions = rays(c, f, x, y)
            to_local = np.linalg.inv(c.in_cam[b, f])
            hit = np.zeros(CELLS ** 3, bool)
            for near, far, ok in segments(layers["z"], layers["count"] * seen):
                d = directions[ok]
                along = (d[None] * (near + np.linspace(0, 1, STEPS_ALONG)[:, None] * (far - near))[..., None]).reshape(-1, 3)
                local = (np.c_[along, np.ones(len(along))] @ to_local.T)[:, :3]
                cell = np.floor(((np.linalg.solve(c.turns[b], local.T).T / c.scales[b] - centre) @ rotation * scale + 0.5) * CELLS).astype(int)
                cell = cell[((cell >= 0) & (cell < CELLS)).all(1)]
                hit[np.ravel_multi_index(cell.T, (CELLS,) * 3)] = True
            K, H, W = c.K[f], *np.asarray(c.depth[f]).shape
            mine = c.inner[f] == b + 1
            cam = (np.c_[local_cells, np.ones(len(local_cells))] @ c.in_cam[b, f].T)[:, :3]
            pu, pv = (K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int), (K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
            on = (cam[:, 2] > 0) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
            projected = np.zeros(CELLS ** 3, bool)
            projected[on] = mine[pv[on] * mine.shape[0] // H, pu[on] * mine.shape[1] // W]
            inside += hit; covered += projected | hit
        filled = (inside / np.maximum(covered, 1)).reshape((CELLS,) * 3).astype(np.float32)
        np.savez(args.out / "decoded" / f"{n}.npz", **skinned(filled, *depth_field(c, b, prefix(c, b, 24), box, FINE), box))
        print(n, "inside cells", int((filled > 0.5).sum()), flush=True)


def true_layers(args):
    args.out.mkdir(parents=True, exist_ok=True)
    for p in sorted(args.items.glob("*.npz")):
        item = np.load(p)
        np.savez_compressed(args.out / p.name, z=item["z"].astype(np.float32) * float(item["scale"]), count=item["count"])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("items"); m.add_argument("--data", required=True); m.add_argument("--split", choices=["train", "val"], required=True); m.add_argument("--clips", nargs="*")
    m.add_argument("--per-body", type=int, default=8); m.add_argument("--margin", type=float, default=3.5); m.add_argument("--workers", type=int, default=6); m.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train"); t.add_argument("--items", type=Path, required=True); t.add_argument("--steps", type=int, default=2000); t.add_argument("--batch", type=int, default=2)
    t.add_argument("--lr", type=float, default=3e-5); t.add_argument("--frozen-blocks", type=int, default=12); t.add_argument("--every", type=int, default=100); t.add_argument("--val", type=Path, required=True); t.add_argument("--val-every", type=int, default=1000); t.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("predict"); r.add_argument("--items", type=Path, required=True); r.add_argument("--weights", type=Path, required=True); r.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("true"); u.add_argument("--items", type=Path, required=True); u.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("fuse"); s.add_argument("--data", required=True); s.add_argument("--items", type=Path); s.add_argument("--layers", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"items": made_items, "train": train, "predict": predicted, "true": true_layers, "fuse": fused_shapes}[args.command](args)


if __name__ == "__main__":
    main()
