import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from genpoint3d.prepare.KubricSequenceDataset import KubricSequenceDataset, _pixel_intrinsics
from genpoint3d.tools.kubric_models import FLIP

OBJECT_HEIGHT = 0.05
SCENE_RADIUS = 10.0
EDGE_PX = 3
PICTURE_CLIPS = ("000000", "000001", "000002")
MODELS = Path("~/models").expanduser()


def scene_regions(root, seq_id, depth):
    data = np.load(os.path.join(root, seq_id, f"{seq_id}.npy"), allow_pickle=True).item()
    T, H, W = depth.shape
    K = _pixel_intrinsics(data, H, W)
    ext = np.linalg.inv(data["matrix_world"]).astype(np.float64)
    ext[:, :3] = np.einsum("ij,tjk->tik", FLIP, ext[:, :3])
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    x = (u[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * depth
    y = (v[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * depth
    cam = np.stack([x, y, depth], -1)
    world = np.einsum("thwj,tjk->thwk", cam - ext[:, None, None, :3, 3], ext[:, :3, :3])
    scene = np.linalg.norm(world[..., :2], axis=-1) < SCENE_RADIUS
    objects = scene & (world[..., 2] > OBJECT_HEIGHT)
    kernel = np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)
    m = objects.astype(np.uint8)
    edges = scene & np.stack([cv2.dilate(f, kernel) != cv2.erode(f, kernel) for f in m])
    return scene, objects, edges, K[:, 0, 0].mean(), K[:, 1, 1].mean()


def errors(pred, true, region):
    p, g = pred[region], true[region]
    ratio = p / g
    return {"absrel": float(np.mean(np.abs(ratio - 1))), "delta1": float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25))}


def clip_scores(pred, true, scene, objects, edges):
    valid = np.isfinite(pred) & (pred > 0) & np.isfinite(true) & (true > 0)
    inside = valid & scene
    regions = {"all": valid, "scene": inside, "objects": valid & objects, "edges": valid & edges}
    size = float(np.median(pred[inside] / true[inside]))
    scaled = pred / size
    out = {"size_ratio": size, "valid_share": float(valid.mean()), "scene_share": float(inside.mean())}
    for name, region in regions.items():
        out[f"{name}_metric"] = errors(pred, true, region)
        out[f"{name}_scaled"] = errors(scaled, true, region)
    frame_ratio = np.array([np.median(pred[t][inside[t]] / true[t][inside[t]]) for t in range(len(pred))])
    out["frame_scale_spread"] = float(frame_ratio.std() / frame_ratio.mean())
    rel = scaled / true - 1
    for name, region in (("scene", inside), ("objects", valid & objects)):
        both = region[1:] & region[:-1]
        steps = [np.mean(np.abs(rel[t + 1][both[t]] - rel[t][both[t]])) for t in range(len(pred) - 1) if both[t].any()]
        out[f"{name}_frame_change"] = float(np.mean(steps))
    return out


def colour(inverse, lo, hi):
    scaled = np.clip((inverse - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def picture(path, frames, pred, true):
    rows = []
    for t in (0, len(true) // 2, len(true) - 1):
        lo, hi = np.quantile(1 / true[t], [0.01, 0.99])
        err = np.clip(np.abs(pred[t] / true[t] - 1) / 0.5, 0, 1)
        err_img = cv2.applyColorMap((err * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        rows.append(np.concatenate([frames[t][..., ::-1], colour(1 / true[t], lo, hi),
                                    colour(1 / np.maximum(pred[t], 1e-3), lo, hi), err_img], 1))
    cv2.imwrite(str(path), np.concatenate(rows, 0))


def resize(depth, H, W):
    return F.interpolate(torch.as_tensor(depth, dtype=torch.float32)[:, None], size=(H, W),
                         mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


def da3_metric_runner():
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(MODELS / "DA3METRIC-LARGE")).to("cuda").eval()

    def run(frames, fx, fy):
        H, W = frames.shape[1:3]
        out = []
        for f in frames:
            net = torch.from_numpy(model.inference([f]).depth[0]).float()
            h, w = net.shape
            focal = (fx * w / W + fy * h / H) / 2
            out.append(focal * net / 300.0)
        return {"da3_metric_large_per_frame": resize(torch.stack(out), H, W)}, {}
    return run


def da3_nested_runner():
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(MODELS / "DA3NESTED-GIANT-LARGE-1.1")).eval()
    model.model.da3.backbone.to(torch.bfloat16)
    model.model.da3_metric.backbone.to(torch.bfloat16)
    model.model.da3.cam_dec.backbone.to(torch.bfloat16)
    model.model.da3.head.forward = partial(model.model.da3.head.forward, chunk_size=2)
    model.to("cuda")

    def run(frames, fx, fy):
        H, W = frames.shape[1:3]
        pred = model.inference(list(frames))
        h, w = pred.depth.shape[1:]
        own_focal = float(np.mean((pred.intrinsics[:, 0, 0] * W / w + pred.intrinsics[:, 1, 1] * H / h) / 2))
        return {"da3_nested_giant_large_1.1_all_frames": resize(pred.depth, H, W)}, {"own_focal_over_true": own_focal / ((fx + fy) / 2)}
    return run


def dp2_runner():
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms("depthpro2-h")

    def run(frames, fx, fy):
        out, extra = {}, {}
        for name, f_px in (("dp2_h_video_true_focal", float(fx)), ("dp2_h_video_own_focal", None)):
            preds = list(model.infer_video((transform(f) for f in frames), f_px=f_px))
            out[name] = torch.stack([p["depth"].float() for p in preds]).cpu().numpy()
            if f_px is None:
                extra["own_focal_over_true"] = float(preds[0]["focallength_px"]) / float(fx)
        return out, extra
    return run


RUNNERS = {"da3_metric": da3_metric_runner, "da3_nested": da3_nested_runner, "dp2": dp2_runner}


def evaluate(args):
    root, out_dir = os.path.expanduser(args.root), Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    run = RUNNERS[args.model]()
    seq_ids = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))[: args.clips]
    logs = {}
    for i, seq_id in enumerate(seq_ids):
        frames = KubricSequenceDataset.load_frames(root, seq_id)
        true = KubricSequenceDataset.load_depths(root, seq_id)
        scene, objects, edges, fx, fy = scene_regions(root, seq_id, true)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        preds, extra = run(frames, fx, fy)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        memory = torch.cuda.max_memory_allocated() / 2**30
        for name, pred in preds.items():
            if pred.shape != true.shape:
                raise ValueError(f"{name} gave {pred.shape} for {seq_id}, true depth is {true.shape}")
            row = {"clip": seq_id, "seconds_per_frame": seconds / len(true) / len(preds), "peak_gb": memory,
                   **extra, **clip_scores(pred, true, scene, objects, edges)}
            if name not in logs:
                logs[name] = open(out_dir / f"{name}.jsonl", "w")
            logs[name].write(json.dumps(row) + "\n")
            logs[name].flush()
            if seq_id in PICTURE_CLIPS:
                picture(out_dir / f"{name}_{seq_id}.png", frames, pred / row["size_ratio"], true)
            print(f"{i + 1}/{len(seq_ids)} {seq_id} {name} scaled scene absrel {row['scene_scaled']['absrel']:.3f} "
                  f"size {row['size_ratio']:.3f} {row['seconds_per_frame']:.3f} s/frame {memory:.2f} GB", flush=True)
    print("COMPARE DEPTH DONE", flush=True)


def summary(args):
    out_dir = Path(args.out).expanduser()
    for path in sorted(out_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        mean = lambda key, sub=None: np.mean([r[key] if sub is None else r[key][sub] for r in rows])
        size = np.array([r["size_ratio"] for r in rows])
        print(f"== {path.stem}  ({len(rows)} clips, scene {mean('scene_share'):.2f} of pixels)")
        for region in ("all", "scene", "objects", "edges"):
            print(f"  {region:8s} metric absrel {mean(region + '_metric', 'absrel'):.3f} delta1 {mean(region + '_metric', 'delta1'):.3f}"
                  f" | scaled absrel {mean(region + '_scaled', 'absrel'):.3f} delta1 {mean(region + '_scaled', 'delta1'):.3f}")
        print(f"  size ratio median {np.median(size):.3f}, clips 10-90% {np.quantile(size, 0.1):.3f}-{np.quantile(size, 0.9):.3f},"
              f" spread of log {np.log(size).std():.3f}")
        print(f"  flicker: frame scale spread {mean('frame_scale_spread'):.4f}, frame-to-frame error change scene"
              f" {mean('scene_frame_change'):.4f} objects {mean('objects_frame_change'):.4f}")
        speed = np.median([r["seconds_per_frame"] for r in rows[1:]])
        own = f", own focal / true {np.median([r['own_focal_over_true'] for r in rows]):.3f}" if "own_focal_over_true" in rows[0] else ""
        print(f"  {speed * 1000:.0f} ms/frame, peak {max(r['peak_gb'] for r in rows):.2f} GB{own}")


p = argparse.ArgumentParser()
p.add_argument("--model", choices=list(RUNNERS))
p.add_argument("--root", default="~/data/kubric")
p.add_argument("--clips", type=int, default=50)
p.add_argument("--out", default="~/depth_check")
p.add_argument("--summary", action="store_true")
args = p.parse_args()
summary(args) if args.summary else evaluate(args)
