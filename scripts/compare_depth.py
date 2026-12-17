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

from genpoint3d.data.KubricSequenceDataset import KubricSequenceDataset, _pixel_intrinsics
from genpoint3d.data.kubric_models import FLIP

OBJECT_HEIGHT = 0.05
SCENE_RADIUS = 10.0
EDGE_PX = 3
MOVING_M = 0.05
MIN_MOVING_POINT_FRAMES = 100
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
    return scene, objects, edges, K[:, 0, 0].mean(), K[:, 1, 1].mean(), data["matrix_world"][:, :3, 3].astype(np.float64)


def similarity_ate(pred, true):
    P, Q = pred - pred.mean(0), true - true.mean(0)
    U, S, Vt = np.linalg.svd(Q.T @ P / len(P))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (P ** 2).sum(1).mean()
    aligned = s * P @ R.T + true.mean(0)
    return float(np.sqrt(((aligned - true) ** 2).sum(1).mean()))


def pinhole_focal(points, H, W):
    v, u = np.meshgrid(np.arange(H) + 0.5 - H / 2, np.arange(W) + 0.5 - W / 2, indexing="ij")
    z = points[..., 2]
    ok = np.isfinite(points).all(-1) & (z > 0)
    rx, ry = points[..., 0][ok] / z[ok], points[..., 1][ok] / z[ok]
    ux, uy = np.broadcast_to(u, z.shape)[ok], np.broadcast_to(v, z.shape)[ok]
    return (np.sum(ux * rx) / np.sum(rx * rx) + np.sum(uy * ry) / np.sum(ry * ry)) / 2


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


def strided_resize(depth, stride, size, H, W):
    h, w = size
    ys = ((torch.arange(H) + 0.5) * h / H - 0.5) / stride / (depth.shape[1] - 1) * 2 - 1
    xs = ((torch.arange(W) + 0.5) * w / W - 0.5) / stride / (depth.shape[2] - 1) * 2 - 1
    grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).expand(len(depth), H, W, 2)
    return F.grid_sample(depth[:, None], grid, align_corners=True, padding_mode="border")[:, 0].numpy()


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


def pi4_runner():
    from PIL import Image
    from pi4 import Pi4
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda().eval()

    def run(frames, fx, fy):
        H, W = frames.shape[1:3]
        s = 512 / max(H, W)
        w, h = max(16, round(W * s / 16) * 16), max(16, round(H * s / 16) * 16)
        video = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS)) for f in frames])
        images = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()
        with torch.inference_mode():
            out = model(images)
        points = out["local_points"][0].float().cpu().numpy()
        focal = pinhole_focal(points, h, w) * W / w
        cam_to_world = out["camera_poses"][0].double().cpu().numpy()
        return {"pi4_512": resize(points[..., 2], H, W)}, {"own_focal_over_true": focal / ((fx + fy) / 2), "cam_to_world": cam_to_world}
    return run


def arrow_runner(stride):
    from dataclasses import fields
    from PIL import Image
    from arrow import ARROW
    from arrow.data.transforms import prepare_images
    from arrow.infer import infer
    from arrow.infer.dataloader import ObservationBatch
    from arrow.tasks.pose import estimate_poses
    model = ARROW.from_pretrained("ifradlin/arrow", device="cpu")
    model.encoder.to(torch.bfloat16)
    encode = model.encoder.forward
    model.encoder.forward = lambda *a, **k: tuple(t.float() if t.is_floating_point() else t for t in encode(*a, **k))
    model.cuda()

    def run(frames, fx, fy):
        T, H, W = frames.shape[:3]
        info = [{"index": t, "name": f"{t:03d}", "timestamp": None, "timestamp_source": None} for t in range(T)]
        images = prepare_images([Image.fromarray(f) for f in frames], info, max_side=504).unsqueeze(0)
        observations = ObservationBatch(images, info)
        h, w = images.shape[-2:]
        result, _ = infer(model, observations, tasks=["depth", "pose"], depth_stride=stride, reference_frame=0, skip_sky=False, decode_chunk_size=20_000)
        groups = {g["task"]: g for g in result.metadata["groups"]}
        d, p = groups["depth"], groups["pose"]
        depth = result.predictions.points[0, d["start"]:d["start"] + d["count"], 2].float().reshape(T, -(-h // stride), -(-w // stride))
        part = slice(p["start"], p["start"] + p["count"])
        predictions = type(result.predictions)(**{f.name: getattr(result.predictions, f.name)[:, part] for f in fields(result.predictions)})
        poses = estimate_poses(predictions, result.queries.xy[:, part], num_frames=T, reference_frame=0)
        if not poses.valid.all():
            raise ValueError(f"ARROW pose fit failed on {(~poses.valid).sum()} frames")
        K = poses.intrinsics[0].double().numpy()
        focal = np.nanmean(K[:, 0, 0] * W / w + K[:, 1, 1] * H / h) / 2
        cam_to_world = poses.camera_to_reference[0].double().numpy()
        return {f"arrow_504_stride{stride}": strided_resize(depth, stride, (h, w), H, W)}, {"own_focal_over_true": focal / ((fx + fy) / 2), "cam_to_world": cam_to_world}
    return run


RUNNERS = {"da3_metric": da3_metric_runner, "da3_nested": da3_nested_runner, "dp2": dp2_runner,
           "pi4": pi4_runner, "arrow": partial(arrow_runner, 4), "arrow_stride2": partial(arrow_runner, 2)}


def evaluate(args):
    root, out_dir = os.path.expanduser(args.root), Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    run = RUNNERS[args.model]()
    seq_ids = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))[: args.clips]
    logs = {}
    for i, seq_id in enumerate(seq_ids):
        frames = KubricSequenceDataset.load_frames(root, seq_id)
        true = KubricSequenceDataset.load_depths(root, seq_id)
        scene, objects, edges, fx, fy, true_centres = scene_regions(root, seq_id, true)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        preds, extra = run(frames, fx, fy)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        memory = torch.cuda.max_memory_allocated() / 2**30
        if "cam_to_world" in extra:
            extra["ate"] = similarity_ate(extra.pop("cam_to_world")[:, :3, 3], true_centres)
            extra["true_path"] = float(np.linalg.norm(np.diff(true_centres, axis=0), axis=1).sum())
        for name, pred in preds.items():
            if pred.shape != true.shape:
                raise ValueError(f"{name} gave {pred.shape} for {seq_id}, true depth is {true.shape}")
            row = {"clip": seq_id, "seconds_per_frame": seconds / len(true) / len(preds), "seconds_per_clip": seconds / len(preds), "peak_gb": memory,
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


def adt_clip(path, frames):
    c = np.load(path)
    images = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for b in c["images_jpeg_bytes"][:frames]])
    w2c = np.load(path.parent.parent / "queries" / path.name)["extrinsics_w2c"][:frames].astype(np.float64)
    return images, c["fx_fy_cx_cy"], c["tracks_XYZ"][:frames].astype(np.float64), c["visibility"][:frames], w2c


def point_scores(pred, fx_fy_cx_cy, xyz, visible, w2c):
    fx, fy, cx, cy = fx_fy_cx_cy
    T, H, W = pred.shape
    u = np.floor(fx * xyz[..., 0] / xyz[..., 2] + cx).astype(int)
    v = np.floor(fy * xyz[..., 1] / xyz[..., 2] + cy).astype(int)
    seen = visible & (xyz[..., 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    t = np.broadcast_to(np.arange(T)[:, None], seen.shape)
    true = xyz[..., 2][seen]
    depth = pred[t[seen], v[seen], u[seen]]
    world = np.einsum("tij,tnj->tni", np.linalg.inv(w2c)[:, :3], np.concatenate([xyz, np.ones_like(xyz[..., :1])], -1))
    centre = np.array([np.median(world[seen[:, n], n], 0) if seen[:, n].any() else np.zeros(3) for n in range(xyz.shape[1])])
    moving = (np.where(seen, np.linalg.norm(world - centre, axis=-1), 0).max(0) > MOVING_M)[None].repeat(T, 0)[seen]
    size = float(np.median(depth / true))
    scaled = depth / size
    return {"size_ratio": size, "point_frames": int(seen.sum()), "moving_share": float(moving.mean()),
            "all_scaled": errors(scaled, true, np.ones_like(moving)), "moving_scaled": errors(scaled, true, moving),
            "still_scaled": errors(scaled, true, ~moving)}


def evaluate_adt(args):
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = Path(args.adt).expanduser()
    run = None if args.model == "dp2_saved" else RUNNERS[args.model]()
    paths = sorted((data / "clips").glob("*.npz"))
    log = None
    for i, path in enumerate(paths):
        frames, intrinsics, xyz, visible, w2c = adt_clip(path, args.frames)
        true_centres = np.linalg.inv(w2c)[:, :3, 3]
        if run is None:
            preds, extra, seconds, memory = {"dp2_h_saved_true_focal": np.load(data / "depth_pro_2" / f"{path.stem}.npy")[: len(frames)]}, {}, float("nan"), float("nan")
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            preds, extra = run(frames, *intrinsics[:2])
            torch.cuda.synchronize()
            seconds, memory = time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**30
        (name, pred), = preds.items()
        if "cam_to_world" in extra:
            cam_to_world = extra.pop("cam_to_world")
            np.savez_compressed(out_dir / f"{name}_{path.stem}.npz", depth=pred.astype(np.float16), cam_to_world=cam_to_world,
                                focal=extra["own_focal_over_true"] * intrinsics[0])
            extra["ate"] = similarity_ate(cam_to_world[:, :3, 3], true_centres)
            extra["true_path"] = float(np.linalg.norm(np.diff(true_centres, axis=0), axis=1).sum())
        if pred.shape != frames.shape[:3]:
            raise ValueError(f"{name} gave {pred.shape} for {path.stem}, frames are {frames.shape[:3]}")
        row = {"clip": path.stem, "frames": len(frames), "seconds_per_frame": seconds / len(frames), "seconds_per_clip": seconds,
               "peak_gb": memory, **extra, **point_scores(pred, intrinsics, xyz, visible, w2c)}
        log = log or open(out_dir / f"{name}.jsonl", "w")
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"{i + 1}/{len(paths)} {path.stem} {name} all absrel {row['all_scaled']['absrel']:.3f} {seconds:.1f} s {memory:.2f} GB", flush=True)
    print("COMPARE DEPTH DONE", flush=True)


def summary(args):
    out_dir = Path(args.out).expanduser()
    for path in sorted(out_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()][: args.clips]
        mean = lambda key, sub=None: np.nanmean([r[key] if sub is None else r[key][sub] for r in rows])
        size = np.array([r["size_ratio"] for r in rows])
        print(f"== {path.stem}  ({len(rows)} clips)")
        for key in (k for k in rows[0] if k.endswith("_scaled")):
            kept = [r for r in rows if key != "moving_scaled" or r["moving_share"] * r["point_frames"] >= MIN_MOVING_POINT_FRAMES]
            scores = [np.mean([r[key][m] for r in kept]) for m in ("absrel", "delta1")]
            print(f"  {key[:-7]:8s} scaled absrel {scores[0]:.3f} delta1 {scores[1]:.3f} ({len(kept)} clips)")
        print(f"  size ratio median {np.median(size):.3f}, clips 10-90% {np.quantile(size, 0.1):.3f}-{np.quantile(size, 0.9):.3f},"
              f" spread of log {np.log(size).std():.3f}")
        if "frame_scale_spread" in rows[0]:
            print(f"  flicker: frame scale spread {mean('frame_scale_spread'):.4f}, frame-to-frame error change scene"
                  f" {mean('scene_frame_change'):.4f} objects {mean('objects_frame_change'):.4f}")
        speed = np.median([r["seconds_per_frame"] for r in rows[1:]])
        own = (f", own focal / true median {np.median([r['own_focal_over_true'] for r in rows]):.3f},"
               f" focal error mean {np.mean([abs(r['own_focal_over_true'] - 1) for r in rows]):.3f}") if "own_focal_over_true" in rows[0] else ""
        ate = (f", ATE mean {mean('ate'):.3f} m (true path mean {mean('true_path'):.2f} m)") if "ate" in rows[0] else ""
        print(f"  {speed * 1000:.0f} ms/frame, {np.median([r['seconds_per_clip'] for r in rows[1:]]):.1f} s/clip,"
              f" peak {max(r['peak_gb'] for r in rows):.2f} GB{own}{ate}")


p = argparse.ArgumentParser()
p.add_argument("--model", choices=[*RUNNERS, "dp2_saved"])
p.add_argument("--root", default="~/data/kubric")
p.add_argument("--clips", type=int, default=50)
p.add_argument("--out", default="~/depth_check")
p.add_argument("--summary", action="store_true")
p.add_argument("--adt", help="the folder with clips/, queries/ and depth_pro_2/ of the TAPVid-3D ADT clips")
p.add_argument("--frames", type=int, default=64)
args = p.parse_args()
summary(args) if args.summary else evaluate_adt(args) if args.adt else evaluate(args)
