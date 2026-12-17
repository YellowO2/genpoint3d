import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from genpoint3d.data.kubric_models import FINE, fetch, poses, shape

VAL_CLIPS = [f"{i:06d}" for i in range(10)]
OBJECTS_PER_CLIP = 3
SCORE_POINTS = 100_000
F_SCORE_AT = (0.01, 0.02)
BACKWARD_QUERIES = 50_000
POSES = ("upright", "frame0")


def val_objects(movi_objects):
    chosen = {}
    for clip in VAL_CLIPS:
        twin = np.load(movi_objects / f"{clip}.npz")
        turn = poses(twin)[0][:, 0]
        fresh = [(str(a), float(s), r) for a, s, r in zip(twin["asset"], twin["scale"], turn) if str(a) not in chosen]
        if len(fresh) < OBJECTS_PER_CLIP:
            raise ValueError(f"clip {clip} has {len(fresh)} objects not chosen already")
        chosen.update({a: (s, r) for a, s, r in fresh[:OBJECTS_PER_CLIP]})
    return [(a, s, r) for a, (s, r) in chosen.items()]


def true_mesh(asset, size, gso):
    fetch(asset, gso)
    corners, walls = shape(asset, gso, size, FINE)
    return trimesh.Trimesh(corners, np.array(walls))


def scores(true, decoded, seed):
    size = (true.bounds[1] - true.bounds[0]).max()
    a = trimesh.sample.sample_surface(true, SCORE_POINTS, seed=seed)[0]
    b = trimesh.sample.sample_surface(decoded, SCORE_POINTS, seed=seed)[0]
    to_decoded, to_true = cKDTree(b).query(a)[0] / size, cKDTree(a).query(b)[0] / size
    out = {"chamfer": float((to_decoded.mean() + to_true.mean()) / 2)}
    for at in F_SCORE_AT:
        recall, precision = (to_decoded < at).mean(), (to_true < at).mean()
        out[f"f_{round(at * 100)}pct"] = float(2 * precision * recall / max(precision + recall, 1e-12))
    return out


def farthest_points(src, batch, ratio, random_start=True, batch_size=None, ptr=None):
    if batch is not None and batch.max() != 0:
        raise ValueError("farthest_points takes one shape at a time")
    count = int(np.ceil(len(src) * ratio))
    chosen = torch.empty(count, dtype=torch.long, device=src.device)
    chosen[0] = torch.randint(len(src), (), device=src.device) if random_start else 0
    nearest = torch.full((len(src),), float("inf"), device=src.device)
    for i in range(1, count):
        nearest = torch.minimum(nearest, (src - src[chosen[i - 1]]).square().sum(1))
        chosen[i] = nearest.argmax()
    return chosen


class Hunyuan3D:
    def __init__(self, code, package, weights, subfolder, uniform, sharp):
        sys.path.insert(0, str(code))
        sys.modules["torch_cluster"] = type(sys)("torch_cluster")
        sys.modules["torch_cluster"].fps = farthest_points
        autoencoders = importlib.import_module(f"{package}.models.autoencoders")
        self.loaders = importlib.import_module(f"{package}.surface_loaders")
        self.export = importlib.import_module(f"{package}.pipelines").export_to_trimesh
        self.vae = autoencoders.ShapeVAE.from_pretrained(weights, subfolder=subfolder, use_safetensors=False, variant="fp16")
        self.loader = self.loaders.SharpEdgeSurfaceLoader(num_uniform_points=uniform, num_sharp_points=sharp)

    def normalised(self, mesh):
        return self.loaders.normalize_mesh(mesh.copy())

    def surface(self, mesh):
        return self.loader(mesh.copy()).to("cuda", torch.float16)

    def encode(self, surface):
        return self.vae.encode(surface, sample_posterior=False)

    def decode(self, latent):
        out = self.vae.latents2mesh(self.vae.decode(latent), output_type="trimesh", bounds=1.01, mc_level=0.0, num_chunks=20000,
                                    octree_resolution=256, mc_algo="mc", enable_pbar=False)
        mesh = self.export(out)[0]
        if mesh is None:
            raise ValueError("marching cubes found no surface")
        return mesh

    def backward_loss(self, latent, points):
        return self.vae.geo_decoder(queries=points[None].to(latent.dtype), latents=self.vae.decode(latent))[0, :, 0].float().square().mean()

    def latent_arrays(self, latent):
        return {"tokens": latent.float().cpu().numpy()[0]}


class Trellis2:
    resolution = 512

    def __init__(self, code):
        sys.path.insert(0, str(code))
        self.o_voxel = importlib.import_module("o_voxel")
        self.sparse = importlib.import_module("trellis2.modules.sparse")
        models = importlib.import_module("trellis2.models")
        self.encoder = models.from_pretrained("microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16").eval().cuda()
        self.decoder = models.from_pretrained("microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16").eval().cuda()
        self.decoder.set_resolution(self.resolution)

    def normalised(self, mesh):
        low, high = mesh.bounds
        out = mesh.copy()
        out.vertices = (mesh.vertices - (low + high) / 2) * (0.99999 / (high - low).max())
        return out

    def surface(self, mesh):
        voxels, dual, crossed = self.o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices=torch.from_numpy(mesh.vertices).float(), faces=torch.from_numpy(mesh.faces).long(), grid_size=self.resolution,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2)
        dual = ((dual * self.resolution - voxels).clamp(0, 1) * 255).to(torch.uint8).float() / 255
        coords = torch.cat([torch.zeros_like(voxels[:, :1]), voxels], 1).int().cuda()
        return self.sparse.SparseTensor(dual.cuda(), coords), self.sparse.SparseTensor(crossed.bool().cuda(), coords)

    def encode(self, surface):
        return self.encoder(*surface)

    def decode(self, latent):
        mesh = self.decoder(latent)[0]
        return trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy())

    def backward_loss(self, latent, points):
        for block in self.decoder.modules():
            if hasattr(block, "use_checkpoint"):
                block.use_checkpoint = True
        decoded = type(self.decoder).__mro__[1].forward(self.decoder, latent)
        return decoded.feats.float().square().mean()

    def latent_arrays(self, latent):
        return {"tokens": latent.feats.float().cpu().numpy(), "cells": latent.coords[:, 1:].cpu().numpy()}


SRC = Path.home() / "src"
MODELS = {
    "hunyuan3d_2_1": lambda: Hunyuan3D(SRC / "Hunyuan3D-2.1" / "hy3dshape", "hy3dshape", "tencent/Hunyuan3D-2.1",
                                       "hunyuan3d-vae-v2-1", 81920, 0),
    "trellis2_512": lambda: Trellis2(SRC / "TRELLIS.2"),
}


def check(model, asset, mesh, out, seed):
    true = model.normalised(mesh)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        surface = model.surface(true)
        torch.cuda.synchronize()
        sampled = time.perf_counter()
        latent = model.encode(surface)
        torch.cuda.synchronize()
        encoded = time.perf_counter()
        decoded = model.decode(latent)
    torch.cuda.synchronize()
    done = time.perf_counter()
    arrays = model.latent_arrays(latent)
    np.savez(out / f"{asset}.latent.npz", **arrays)
    decoded.export(out / f"{asset}.decoded.ply")
    true.export(out / f"{asset}.true.ply")
    return {"asset": asset, "latent": list(arrays["tokens"].shape), "sample_s": sampled - start, "encode_s": encoded - sampled,
            "decode_s": done - encoded, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, **scores(true, decoded, seed)}, latent


def backward(model, latent, true):
    near = trimesh.sample.sample_surface(true, BACKWARD_QUERIES, seed=0)[0] + np.random.default_rng(0).normal(0, 0.02, (BACKWARD_QUERIES, 3))
    points = torch.from_numpy(near).float().cuda()
    timings = []
    for _ in range(3):
        tokens = latent.feats if hasattr(latent, "feats") else latent
        grad_tokens = tokens.detach().clone().requires_grad_()
        code = latent.replace(grad_tokens) if hasattr(latent, "feats") else grad_tokens
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.backward_loss(code, points).backward()
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        if not torch.isfinite(grad_tokens.grad).all() or grad_tokens.grad.abs().max() == 0:
            raise ValueError("the latent's gradient is zero or not finite")
    return {"queries": BACKWARD_QUERIES, "dtype": str(tokens.dtype), "seconds": min(timings), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def shaded_points(mesh, count, seed):
    points, face = trimesh.sample.sample_surface(mesh, count, seed=seed)
    light = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])
    return points, 0.25 + 0.75 * np.abs(mesh.face_normals[face] @ light)


def picture(root, models, pose, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {m: {r["asset"]: r for r in json.loads((root / m / "scores.json").read_text())[pose]["rows"]} for m in models}
    ranked = sorted((r for r in rows[models[0]].values() if all(r["asset"] in rows[m] for m in models)), key=lambda r: r["chamfer"])
    shown = [ranked[i]["asset"] for i in np.linspace(0, len(ranked) - 1, 6).round().astype(int)]
    lines = [("true", models[0])] + [(m, m) for m in models]
    figure = plt.figure(figsize=(18, 3.2 * len(lines)))
    for column, asset in enumerate(shown):
        for line, (kind, model) in enumerate(lines):
            mesh = trimesh.load(root / model / pose / f"{asset}.{'true' if kind == 'true' else 'decoded'}.ply", process=False)
            points, shade = shaded_points(mesh, 30_000, 0)
            axes = figure.add_subplot(len(lines), 6, line * 6 + column + 1, projection="3d")
            axes.scatter(points[:, 0], points[:, 2], -points[:, 1], c=shade, cmap="gray", vmin=0, vmax=1, s=0.6, linewidths=0)
            half = np.abs(mesh.bounds).max()
            axes.set_xlim(-half, half), axes.set_ylim(-half, half), axes.set_zlim(-half, half)
            axes.set_box_aspect((1, 1, 1))
            axes.view_init(elev=20, azim=-60)
            axes.set_axis_off()
            r = rows[model][asset]
            title = f"{asset[:30]}\ntrue ({pose})" if kind == "true" else f"{model}: chamfer {r['chamfer']:.4f}, F@1% {r['f_1pct']:.2f}"
            axes.set_title(title, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=100)


def summary(rows):
    keys = ["chamfer", "f_1pct", "f_2pct", "sample_s", "encode_s", "decode_s", "peak_gib"]
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "median": float(np.median([r[k] for r in rows]))} for k in keys}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(MODELS))
    p.add_argument("--picture", nargs="+", choices=sorted(MODELS))
    p.add_argument("--pose", choices=POSES, default="frame0")
    p.add_argument("--movi-objects", type=Path, default=Path.home() / "data" / "movi_objects")
    p.add_argument("--gso", type=Path, default=Path.home() / "data" / "gso")
    p.add_argument("--out", type=Path, default=Path.home() / "shape_vae_check")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.picture:
        picture(args.out, args.picture, args.pose, args.out / "picture.png")
        return
    model = MODELS[args.model]()
    rows, report = {pose: [] for pose in POSES}, {}
    for i, (asset, size, turn) in enumerate(val_objects(args.movi_objects)[: args.limit]):
        upright = true_mesh(asset, size, args.gso)
        placed = upright.copy()
        placed.vertices = upright.vertices @ turn.T
        for pose, mesh in zip(POSES, (upright, placed)):
            out = args.out / args.model / pose
            out.mkdir(parents=True, exist_ok=True)
            row, latent = check(model, asset, mesh, out, i)
            rows[pose].append(row)
            print(f"{pose:8s} {asset[:40]:40s} latent {row['latent']} chamfer {row['chamfer']:.4f} F@1% {row['f_1pct']:.3f} F@2% {row['f_2pct']:.3f} "
                  f"sample {row['sample_s']:.2f} s encode {row['encode_s']:.2f} s decode {row['decode_s']:.2f} s peak {row['peak_gib']:.2f} GiB", flush=True)
            if "backward" not in report:
                report["backward"] = backward(model, latent, model.normalised(mesh))
                print(f"decode plus backward: {report['backward']}", flush=True)
        for pose in POSES:
            report[pose] = {"summary": summary(rows[pose]), "rows": rows[pose]}
        (args.out / args.model / "scores.json").write_text(json.dumps(report, indent=1))
    for pose in POSES:
        print(f"{pose}: {len(rows[pose])} objects, latent {rows[pose][0]['latent']}")
        for k, v in report[pose]["summary"].items():
            print(f"  {k}: mean {v['mean']:.4f}, median {v['median']:.4f}")

if __name__ == "__main__":
    main()
