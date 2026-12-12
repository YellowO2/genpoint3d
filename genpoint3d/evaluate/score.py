import random
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from genpoint3d.evaluate.tapvid3d_metrics import compute_tapvid3d_metrics

THRESHOLDS = (1, 2, 4, 8, 16)
SHORT_SIDE = 256
STATIC_M = 0.02
SHORT_S = 1.0
MASKS = ("static", "moving_seen", "moving_hidden", "moving_hidden_short", "moving_hidden_long", "hidden_pooled")
OFFICIAL = ("hidden_pooled",)
FULL = ("aj", "oa", "apd_official")
INPUTS = ("true", "estimated")
WIDTH = 26
SEED = 0
OUTPUTS = Path("outputs")


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def predicted(model, clip):
    pred, visible = model.predict(clip)
    if pred.shape[0] != clip.length or visible.shape != pred.shape[:2]:
        raise ValueError(f"{clip.name}: {pred.shape} tracks and {visible.shape} visibility answered, {clip.length} frames asked")
    return pred, visible


def scored(model, clip, truth, setting, with_official):
    return score(*predicted(model, clip), clip.world_to_cam, truth, setting, with_official)


def transform(points, pose):
    return (pose[..., None, :3, :3] @ points[..., None])[..., 0] + pose[..., None, :3, 3]


def to_first_camera(cam, world_to_cam):
    return transform(transform(cam, np.linalg.inv(world_to_cam)), world_to_cam[0])


def first_hit(clip, meshes, poses):
    hit = np.full(len(clip.query_t), -1)
    for t in np.unique(clip.query_t):
        rows = np.flatnonzero(clip.query_t == t)
        scene = o3d.t.geometry.RaycastingScene()
        owner = {scene.add_triangles(o3d.core.Tensor(transform(np.asarray(m.vertices), P).astype(np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32))): k
                 for k, m in meshes.items() for P in [clip.world_to_cam[t] @ poses[t, k]]}
        rays = np.c_[clip.query_xy[rows], np.ones(len(rows))] @ np.linalg.inv(clip.intrinsics).T
        ids = scene.cast_rays(o3d.core.Tensor(np.c_[np.zeros_like(rays), rays].astype(np.float32)))["geometry_ids"].numpy()
        hit[rows] = [owner.get(int(i), -1) for i in ids]
    return hit


def objects_to_points(clip, meshes, poses):
    world = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
    out = np.repeat(world[None], clip.length, 0)
    hit = first_hit(clip, meshes, poses) if meshes else np.full(len(world), -1)
    for k in meshes:
        rows = np.flatnonzero(hit == k)
        at = poses[clip.query_t[rows], k]
        local = np.einsum("nji,nj->ni", at[:, :3, :3], world[rows] - at[:, :3, 3])
        out[:, rows] = np.einsum("tij,nj->tni", poses[:, k, :3, :3], local) + poses[:, None, k, :3, 3]
    return transform(out, clip.world_to_cam[0])


def median_scale(pred, truth, vis):
    return np.median(np.linalg.norm(truth[vis], axis=-1)) / np.median(np.linalg.norm(pred[vis], axis=-1))


def resize_intrinsics(K, hw):
    K = K.clone()
    K[..., :2, :] *= SHORT_SIDE / min(hw)
    return K


def metres_per_px(depth, K):
    focal = (K[..., 0, 0] * K[..., 1, 1]).sqrt()
    return (depth.abs() / focal[..., None].clamp(min=1e-12)).clamp(min=1e-12)


def within(dist_sq, per_px):
    return [dist_sq < (h * per_px).pow(2) for h in THRESHOLDS]


def sightings(visible):
    T, N = visible.shape
    frame = np.arange(T)[:, None]
    last = np.maximum.accumulate(np.where(visible, frame, -1), 0)
    first = np.flip(np.minimum.accumulate(np.flip(np.where(visible, frame, T), 0), 0), 0)
    before = np.vstack([np.full((1, N), -1), last[:-1]])
    after = np.vstack([first[1:], np.full((1, N), T)])
    ref = np.where(last >= 0, last, first)
    other = np.where(last >= 0, before[ref, np.arange(N)], after[ref, np.arange(N)])
    return ref, other


def given_frames(truth):
    return (np.arange(len(truth.tracks)) < truth.given)[:, None]


def before_body_seen(truth):
    if truth.segment is None:
        return np.zeros(truth.visible.shape, bool)
    body = truth.segment[truth.points]
    if (body < 0).any():
        raise ValueError(f"a point's body id is {body.min()}")
    seen = truth.visible & given_frames(truth)
    T = len(seen)
    first = np.full(body.max() + 1, T)
    np.minimum.at(first, body, np.where(seen.any(0), seen.argmax(0), T))
    return (body > 0) & (np.arange(T)[:, None] < first[body])


def masks(truth, world):
    static = np.broadcast_to(np.linalg.norm(world - np.median(world, 0), axis=-1).max(0) < STATIC_M, truth.visible.shape)
    seen = truth.visible & given_frames(truth)
    ref, _ = sightings(seen)
    short = np.abs(np.arange(len(seen))[:, None] - ref) <= SHORT_S * truth.fps
    return {"static": static, "moving_seen": ~static & seen, "moving_hidden": ~static & ~seen, "moving_hidden_short": ~static & ~seen & short,
            "moving_hidden_long": ~static & ~seen & ~short, "hidden_pooled": ~truth.visible & given_frames(truth)}


def apd(pred, world, mask, depth, truth):
    if not mask.any():
        return float("nan")
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
    m = t(mask).bool()
    per_px = metres_per_px(t(depth), resize_intrinsics(t(truth.intrinsics), truth.size))
    hits = within((t(pred) - t(world)).pow(2).sum(-1), per_px)
    return torch.stack([(h & m).sum() / m.sum().clamp(min=1) for h in hits]).mean().item()


def in_cameras(pred, world_to_cam):
    return transform(transform(pred, np.linalg.inv(world_to_cam[0])), world_to_cam)


def checked(pred, pred_visible, truth):
    if pred.shape != truth.tracks.shape or pred_visible.shape != truth.visible.shape or pred_visible.dtype != bool:
        raise ValueError(f"prediction {pred.shape} with visibility {pred_visible.dtype} {pred_visible.shape}, "
                         f"truth {truth.tracks.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("the prediction has NaN or inf")


def scale_of(cam_pred, pred_visible, truth, setting):
    if setting == "true":
        return 1.0
    g = truth.given
    scale = median_scale(cam_pred, truth.tracks[:g], truth.visible[:g] & pred_visible[:g])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"no median scale: {scale}")
    return scale


def official(cam_pred, pred_visible, truth, scored):
    if truth.given != len(truth.tracks):
        raise ValueError("AJ, OA and apd_official are scored only with the whole video given")
    K = truth.intrinsics
    m = compute_tapvid3d_metrics(gt_occluded=~truth.visible, gt_tracks=truth.tracks, pred_occluded=~pred_visible,
                                 pred_tracks=cam_pred,
                                 intrinsics_params=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]) * SHORT_SIDE / min(truth.size),
                                 scaling="none", order="t n", evaluation_weights=scored.astype(float))
    n = int((truth.visible & scored).sum())
    return {"aj": float(m["average_jaccard"][0]), "oa": float(m["occlusion_accuracy"][0]),
            "apd_official": float(m["average_pts_within_thresh"][0]), "aj_n": n, "oa_n": int(scored.sum()), "apd_official_n": n}


def score(pred, pred_visible, cameras, truth, setting, with_official):
    checked(pred, pred_visible, truth)
    cam_pred = in_cameras(pred[:truth.given], cameras[:truth.given])
    scale = scale_of(cam_pred, pred_visible, truth, setting)
    world = to_first_camera(truth.tracks, truth.world_to_cam)
    z = np.abs(truth.tracks[..., 2])
    reach = np.where(truth.visible & given_frames(truth), z, np.linalg.norm(truth.tracks, axis=-1))
    unscored = before_body_seen(truth)
    out = {"unscored_n": None if truth.segment is None else int(unscored.sum())}
    for name, mask in masks(truth, world).items():
        out[name] = apd(pred * scale, world, mask & ~unscored, z if name in OFFICIAL else reach, truth)
        out[f"{name}_n"] = int((mask & ~unscored).sum())
    return {**out, **official(cam_pred * scale, pred_visible, truth, ~unscored)} if with_official else out


def columns(scores):
    return [n for n in MASKS + FULL if n in scores]


def spread(values, draws=1000):
    v = torch.as_tensor(np.asarray(values, dtype=np.float64)).float()
    v = v[~v.isnan()]
    if len(v) < 2:
        return float("nan")
    g = torch.Generator().manual_seed(0)
    means = v[torch.randint(len(v), (draws, len(v)), generator=g)].mean(1)
    lo, hi = means.quantile(torch.tensor([0.025, 0.975]))
    return ((hi - lo) / 2).item()


def mean(values):
    return torch.as_tensor(np.asarray(values, dtype=np.float64)).float().nanmean().item()


def paired(per_clip, ref_per_clip):
    if sorted(per_clip) != sorted(ref_per_clip):
        raise ValueError("the run and its reference are scored on different clips")
    out = {}
    for name in columns(set(next(iter(per_clip.values()))) & set(next(iter(ref_per_clip.values())))):
        changed = [c for c in per_clip if per_clip[c][f"{name}_n"] != ref_per_clip[c][f"{name}_n"]]
        if changed:
            raise ValueError(f"{name} is scored on {per_clip[changed[0]][f'{name}_n']} point-frames in {changed[0]}, "
                             f"its reference on {ref_per_clip[changed[0]][f'{name}_n']}: rescore the reference")
        diff = [per_clip[c][name] - ref_per_clip[c][name] for c in per_clip]
        gap, pm = mean(diff), spread(diff)
        out[name] = (gap, pm, "within +-" if not abs(gap) > pm else ("better" if gap > 0 else "worse"))
    return out


def unscored_line(per_clip):
    counts = [c["unscored_n"] for c in per_clip if c["unscored_n"] is not None]
    return (f"{sum(counts)} point-frames not scored, before their body is first seen; "
            f"{len(per_clip) - len(counts)} of {len(per_clip)} clips carry no body per point, so nothing left out there")


def summary(per_clip):
    return {name: (mean([c[name] for c in per_clip]), spread([c[name] for c in per_clip]), sum(c[f"{name}_n"] for c in per_clip))
            for name in columns(per_clip[0])}


def header(names):
    return f"{'':36}" + "".join(f"{name:>{WIDTH}}" for name in names)


def table(rows):
    names = columns({n for r in rows.values() for n in r})
    lines = [header(names)]
    for label, s in rows.items():
        lines.append(f"{label:36}" + "".join(f"{f'{s[n][0]:.3f}+-{s[n][1]:.3f} n={s[n][2]}':>{WIDTH}}" if n in s else f"{'-':>{WIDTH}}"
                                             for n in names))
    return "\n".join(lines)


def gaps(rows):
    names = columns({n for r in rows.values() for n in r})
    lines = [header(names)]
    for label, g in rows.items():
        lines.append(f"{label:36}" + "".join(f"{f'{g[n][0]:+.3f}+-{g[n][1]:.3f} {g[n][2]}':>{WIDTH}}" if n in g else f"{'-':>{WIDTH}}"
                                             for n in names))
    return "\n".join(lines)
