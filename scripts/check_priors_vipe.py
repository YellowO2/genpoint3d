import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from genpoint3d.harness.baselines import guess
from genpoint3d.harness.clips import load, split
from genpoint3d.harness.score import MASKS, given_frames, score, to_first_camera
from genpoint3d.prepare.KubricSequenceDataset import KubricSequenceDataset
from genpoint3d.inputs.main import priors
from genpoint3d.inputs.Vipe import Vipe

KUBRIC_CLIPS = 3
ADT_CLIPS = ("Apartment_release_clean_seq140_3", "Lite_release_recognition_BirdHouseToy_seq030_6")
DELTA = 1.25
WARM_FRAMES = 32


def umeyama(source, target, with_scale):
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    U, S, Vt = np.linalg.svd(b.T @ a / len(a))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean() if with_scale else 1.0
    return s, R, mu_t - s * R @ mu_s


def angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def relative_errors(est_c2w, true_c2w, scale):
    est = est_c2w.copy()
    est[:, :3, 3] *= scale
    rel_est = np.linalg.inv(est[:-1]) @ est[1:]
    rel_true = np.linalg.inv(true_c2w[:-1]) @ true_c2w[1:]
    err = np.linalg.inv(rel_true) @ rel_est
    return float(np.sqrt((np.linalg.norm(err[:, :3, 3], axis=-1) ** 2).mean())), float(np.sqrt((angle_deg(err[:, :3, :3]) ** 2).mean()))


def fov_deg(focal, side):
    return np.degrees(2 * np.arctan(side / 2 / focal))


def camera_errors(est_w2c, true_w2c, est_K, true_K, height):
    est_c2w, true_c2w = np.linalg.inv(est_w2c), np.linalg.inv(true_w2c)
    c_est, c_true = est_c2w[:, :3, 3], true_c2w[:, :3, 3]
    out = {"path_length": float(np.linalg.norm(np.diff(c_true, axis=0), axis=-1).sum())}
    for name, with_scale in (("sim3", True), ("se3", False)):
        s, R, t = umeyama(c_est, c_true, with_scale)
        out[f"ate_{name}"] = float(np.sqrt((np.linalg.norm(c_est @ (s * R).T + t - c_true, axis=-1) ** 2).mean()))
        out[f"rte_{name}"], out[f"rre_{name}_deg"] = relative_errors(est_c2w, true_c2w, s)
        out[f"scale_{name}"] = float(s)
    out["focal_err_deg"] = float(abs(fov_deg(est_K[1, 1], height) - fov_deg(true_K[1, 1], height)))
    out["focal_ratio"] = float(est_K[1, 1] / true_K[1, 1])
    return out


def depth_errors(pred, true, frame):
    known = np.isfinite(true) & (true > 0)
    valid = known & (pred > 0)
    p, g, f = pred[valid], true[valid], frame[valid]
    scale = float(np.median(g / p))
    out = {"pred_missing_share": float(1 - valid.sum() / known.sum()), "median_scale": scale}
    for name, s in (("metric", 1.0), ("scaled", scale)):
        ratio = p * s / g
        out[f"absrel_{name}"] = float(np.mean(np.abs(ratio - 1)))
        out[f"delta1_{name}"] = float(np.mean(np.maximum(ratio, 1 / ratio) < DELTA))
    per_frame = np.array([np.median(g[f == t] / p[f == t]) for t in np.unique(f)])
    out["frame_scale_spread"] = float(per_frame.std() / per_frame.mean())
    return out


def true_pixels(truth, given):
    cam = truth.tracks[:given]
    uv = cam[..., :2] / cam[..., 2:] * np.diag(truth.intrinsics)[:2] + truth.intrinsics[:2, 2]
    H, W = truth.size
    inside = (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H) & (cam[..., 2] > 0)
    return uv, truth.visible[:given] & inside


def sample(maps, uv, seen):
    H, W = maps.shape[1:]
    x = np.clip(np.floor(uv[..., 0]).astype(int), 0, W - 1)
    y = np.clip(np.floor(uv[..., 1]).astype(int), 0, H - 1)
    values = maps[np.arange(len(maps))[:, None], y, x]
    return np.where(seen, values, 0.0)


def lifted(truth, uv, seen, depth, K, w2c):
    given = len(w2c)
    rays = np.concatenate([uv, np.ones_like(uv[..., :1])], -1) @ np.linalg.inv(K).T
    first = to_first_camera(rays * depth[..., None], w2c)
    tracks = np.zeros_like(truth.tracks)
    tracks[:given] = first
    seen_all = np.zeros(truth.visible.shape, bool)
    seen_all[:given] = seen
    return guess(tracks, seen_all, seen_all.argmax(0), given_frames(truth), False)


def check(path, vipe, kubric_root):
    clip, truth = load(path, "true", "forecasting")
    G = truth.given
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = priors(clip.frames, clip.fps, vipe)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if result.depth.shape != clip.frames.shape[:3]:
        raise ValueError(f"{clip.name}: depth {result.depth.shape}, frames {clip.frames.shape}")
    out = {"clip": clip.name, "frames": G, "size": list(truth.size), "seconds": seconds, "seconds_per_frame": seconds / G,
           "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
           "camera": camera_errors(result.world_to_cam, truth.world_to_cam[:G], result.intrinsics, truth.intrinsics, truth.size[0])}
    uv, seen = true_pixels(truth, G)
    true_z = np.where(seen, truth.tracks[:G, :, 2], 0.0)
    vipe_z = sample(result.depth, uv, seen)
    frame_of = np.broadcast_to(np.arange(G)[:, None], seen.shape)
    if kubric_root is None:
        out["depth"] = depth_errors(vipe_z[seen], true_z[seen], frame_of[seen])
        out["depth_truth"] = "sparse: true z of the seen track points"
    else:
        dense = KubricSequenceDataset.load_depths(str(kubric_root), clip.name)[:G]
        out["depth"] = depth_errors(result.depth, dense, np.broadcast_to(np.arange(G)[:, None, None], dense.shape))
        out["depth_truth"] = "dense depth maps"
    out["depth_at_tracks"] = depth_errors(vipe_z[seen], true_z[seen], frame_of[seen])
    scale = out["depth_at_tracks"]["median_scale"]
    seen = seen & (vipe_z > 0)
    kept = seen.any(0)
    out["lift"] = {"seen_dropped_share": float(1 - seen.sum() / (true_z > 0).sum()), "points_dropped": int((~kept).sum()),
                   "points": int(kept.size)}
    truth = replace(truth, tracks=truth.tracks[:, kept], visible=truth.visible[:, kept], points=truth.points[kept])
    uv, seen, true_z, vipe_z = uv[:, kept], seen[:, kept], true_z[:, kept], vipe_z[:, kept]
    true_w2c = truth.world_to_cam[:G]
    vipe_w2c_metric = result.world_to_cam.copy()
    vipe_w2c_metric[:, :3, 3] *= scale
    rows = {
        "true camera, true depth": (true_z, truth.intrinsics, true_w2c),
        "vipe camera, vipe depth": (vipe_z, result.intrinsics, result.world_to_cam),
        "true camera, vipe depth (depth scale)": (vipe_z * scale, truth.intrinsics, true_w2c),
        "vipe camera (depth scale), true depth": (true_z, result.intrinsics, vipe_w2c_metric),
    }
    out["apd"] = {name: score(lifted(truth, uv, seen, z, K, w2c), truth.visible, truth.world_to_cam, truth, "estimated", False) for name, (z, K, w2c) in rows.items()}
    return out


def show(r):
    c, d = r["camera"], r["depth"]
    print(f"== {r['clip']}  {r['frames']} frames {r['size']}  {r['seconds_per_frame']:.3f} s/frame  peak {r['peak_gb']:.1f} GB")
    print(f"  lift: {r['lift']}")
    print(f"  camera: path {c['path_length']:.3f}  ATE sim3 {c['ate_sim3']:.4f}  se3 {c['ate_se3']:.4f}  scale {c['scale_sim3']:.3f}"
          f"  RTE {c['rte_sim3']:.4f}  RRE {c['rre_sim3_deg']:.3f} deg  focal err {c['focal_err_deg']:.2f} deg (fx ratio {c['focal_ratio']:.3f})")
    for key in ("depth", "depth_at_tracks"):
        d = r[key]
        print(f"  {key}: AbsRel {d['absrel_scaled']:.4f}  d1.25 {d['delta1_scaled']:.4f} (median scale {d['median_scale']:.3f};"
              f" metric AbsRel {d['absrel_metric']:.4f} d1.25 {d['delta1_metric']:.4f}; frame scale spread {d['frame_scale_spread']:.4f};"
              f" missing {d['pred_missing_share']:.4f})")
    for name, s in r["apd"].items():
        print(f"  {name:40s}" + "  ".join(f"{m} {s[m]:.3f}" for m in MASKS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    start = time.perf_counter()
    vipe = Vipe()
    print(f"ViPE built in {time.perf_counter() - start:.1f} s", flush=True)
    kubric = [(path, path.parent) for path in split(args.data, "val")[:KUBRIC_CLIPS]]
    adt = [(path, None) for path in split(args.data, "adt") if path.stem in ADT_CLIPS]
    warm, _ = load(adt[0][0], "true", "forecasting")
    start = time.perf_counter()
    priors(warm.frames[:WARM_FRAMES], warm.fps, vipe)
    print(f"warm-up on {WARM_FRAMES} frames, models loaded, {time.perf_counter() - start:.1f} s", flush=True)
    results = []
    for path, kubric_root in kubric + adt:
        results.append(check(path, vipe, kubric_root))
        show(results[-1])
        Path(args.out).write_text(json.dumps(results, indent=1))
    print("=== CHECK PRIORS DONE ===", flush=True)


if __name__ == "__main__":
    main()
