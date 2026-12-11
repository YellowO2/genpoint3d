"""Step 3 check: TRELLIS.2 zero-shot, shape part only, on each body's view (the frame and mask 3D-Fixer gets), placed on the seen points by scaled ICP from many turns, scored on the never-seen side."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from genpoint3d.shape.evaluate.score import score, surface
from genpoint3d.shape.load_example import load_example
from genpoint3d.shape.tools.true_mesh import true_mesh

SETTINGS = {"1024_cascade_12": ("1024_cascade", 12), "512_12": ("512", 12), "512_6": ("512", 6), "512_3": ("512", 3), "512_1": ("512", 1)}
SMALL_PX, ICP_STEPS, ICP_POINTS, SEED = (20, 60), 30, 2000, 42
KEYS = ("unseen_chamfer_share", "unseen_covered", "chamfer_share", "iou")


def load_pipeline(weights):
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg

    config = json.loads((weights / "pipeline.json").read_text())
    config["args"]["models"] = {k: v for k, v in config["args"]["models"].items() if not k.startswith("tex_")}
    config["args"]["image_cond_model"]["args"]["model_name"] = str(weights / "dinov3-vitl16")
    (weights / "pipeline_shape.json").write_text(json.dumps(config))
    rembg.BiRefNet = lambda model_name: None
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(weights), "pipeline_shape.json")
    pipe.low_vram = False
    pipe.cuda()
    return pipe


def view(body):
    return Image.fromarray(np.dstack([body.image, body.image_mask.astype(np.uint8) * 255]), "RGBA")


@torch.no_grad()
def make_mesh(pipe, image, kind, steps):
    params = {"steps": steps}
    image = pipe.preprocess_image(image)
    torch.manual_seed(SEED)
    cond_512 = pipe.get_cond([image], 512)
    coords = pipe.sample_sparse_structure(cond_512, 32, 1, params)
    if kind == "512":
        slat, resolution = pipe.sample_shape_slat(cond_512, pipe.models["shape_slat_flow_model_512"], coords, params), 512
    else:
        cond_1024 = pipe.get_cond([image], 1024)
        slat, resolution = pipe.sample_shape_slat_cascade(cond_512, cond_1024, pipe.models["shape_slat_flow_model_512"], pipe.models["shape_slat_flow_model_1024"], 512, 1024, coords, params)
    mesh = pipe.decode_shape_slat(slat, resolution)[0][0]
    mesh.fill_holes()
    return mesh.vertices.float().cpu().numpy(), mesh.faces.cpu().numpy()


def generate(args, names):
    pipe = load_pipeline(Path(args.weights))
    first = load_example(Path(args.val) / f"{names[0]}.npz").body
    make_mesh(pipe, view(first), "1024_cascade", 2)
    for label in args.settings:
        kind, steps = SETTINGS[label]
        out = Path(args.out) / label
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            body = load_example(Path(args.val) / f"{name}.npz").body
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            vertices, faces = make_mesh(pipe, view(body), kind, steps)
            torch.cuda.synchronize()
            seconds = time.time() - start
            peak = torch.cuda.max_memory_allocated() / 1e9
            np.savez(out / f"{name}.npz", vertices=vertices, faces=faces, seconds=seconds, peak_gb=peak)
            print(f"{label} {name}: {seconds:.1f} s, {peak:.1f} GB, {len(faces)} faces", flush=True)


def similarity(a, b):
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / A.var(0).sum()
    return s, R, cb - s * R @ ca


def principal_extent(points):
    centred = points - points.mean(0)
    return np.ptp(centred @ np.linalg.svd(centred, full_matrices=False)[2].T, 0).max()


def place(vertices, faces, target):
    rng = np.random.default_rng(0)
    made = surface(vertices, faces)
    made = made[rng.permutation(len(made))[:ICP_POINTS]]
    target = target[rng.permutation(len(target))[:ICP_POINTS]]
    scale = principal_extent(target) / principal_extent(made)
    starts = np.concatenate([Rotation.create_group("O").as_matrix(), Rotation.random(64, random_state=0).as_matrix()])
    best = (np.inf, None)
    for turn in starts:
        s, R, t = scale, turn, target.mean(0) - scale * turn @ made.mean(0)
        for _ in range(ICP_STEPS):
            moved = s * made @ R.T + t
            index = cKDTree(moved).query(target)[1]
            s2, R2, t2 = similarity(moved[index], target)
            s, R, t = s2 * s, R2 @ R, s2 * R2 @ t + t2
        gap = cKDTree(s * made @ R.T + t).query(target)[0].mean()
        if gap < best[0]:
            best = (gap, (s, R, t))
    s, R, t = best[1]
    return s * vertices @ R.T + t


def score_body(job):
    mesh_file, val_file, gso, px = job
    example = load_example(val_file)
    seen, size = example.body.points.astype(np.float64), example.size
    true_vertices, true_faces = true_mesh(example.asset, size, gso)
    true = surface(true_vertices, true_faces)
    saved = np.load(mesh_file)
    placed = place(saved["vertices"].astype(np.float64), saved["faces"], seen)
    oracle = place(saved["vertices"].astype(np.float64), saved["faces"], true)
    return {"body": example.name, "px": px, "seconds": float(saved["seconds"]), "peak_gb": float(saved["peak_gb"]),
            "placed": score(surface(placed, saved["faces"]), true, seen, size).__dict__,
            "oracle": score(surface(oracle, saved["faces"]), true, seen, size).__dict__,
            "size_ratio": float(principal_extent(placed) / principal_extent(true_vertices))}


def score_all(args, names):
    px = {r["body"]: r["px"] for r in json.loads(Path(args.px).read_text())}
    lines = []
    with ProcessPoolExecutor(args.workers) as pool:
        for label in args.settings:
            folder = Path(args.out) / label
            jobs = [(folder / f"{n}.npz", Path(args.val) / f"{n}.npz", args.gso, px[n]) for n in names]
            rows = list(pool.map(score_body, jobs))
            (folder / "scores.json").write_text(json.dumps(rows, indent=1))
            line = f"{label}: {np.mean([r['seconds'] for r in rows]):.1f} s a body, {np.max([r['peak_gb'] for r in rows]):.1f} GB peak, size ratio median {np.median([r['size_ratio'] for r in rows]):.2f}"
            for group, keep in (("all", lambda p: True), ("over 60 px", lambda p: p > SMALL_PX[1]), ("20-60 px", lambda p: SMALL_PX[0] <= p <= SMALL_PX[1])):
                kept = [r for r in rows if keep(r["px"])]
                for where in ("placed", "oracle"):
                    line += f" | {group} n={len(kept)} {where} never-seen {np.nanmean([r[where]['unseen_chamfer_share'] for r in kept]):.3f}"
            line += f" | whole chamfer placed {np.mean([r['placed']['chamfer_share'] for r in rows]):.4f} IoU {np.mean([r['placed']['iou'] for r in rows]):.3f}"
            print(line, flush=True)
            lines.append(line)
    (Path(args.out) / "summary.txt").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["generate", "score"])
    p.add_argument("--weights")
    p.add_argument("--val", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--gso")
    p.add_argument("--px", help="json rows with each body's px")
    p.add_argument("--settings", nargs="+", default=list(SETTINGS))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    names = Path(args.names).read_text().split()
    generate(args, names) if args.mode == "generate" else score_all(args, names)


if __name__ == "__main__":
    main()
