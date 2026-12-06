import numpy as np
import torch

THRESHOLDS = (1, 2, 4, 8, 16)
SHORT_SIDE = 256
STATIC_M = 0.02
SHORT_S = 1.0
MASKS = ("static", "moving_seen", "moving_hidden_short", "moving_hidden_long", "hidden_pooled")
OFFICIAL = ("hidden_pooled",)
WIDTH = 26


def transform(points, pose):
    return (pose[..., None, :3, :3] @ points[..., None])[..., 0] + pose[..., None, :3, 3]


def to_first_camera(cam, world_to_cam):
    return transform(transform(cam, np.linalg.inv(world_to_cam)), world_to_cam[0])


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


def masks(truth, world):
    static = np.broadcast_to(np.linalg.norm(world - np.median(world, 0), axis=-1).max(0) < STATIC_M, truth.visible.shape)
    seen = truth.visible & given_frames(truth)
    ref, _ = sightings(seen)
    short = np.abs(np.arange(len(seen))[:, None] - ref) <= SHORT_S * truth.fps
    return {"static": static, "moving_seen": ~static & seen, "moving_hidden_short": ~static & ~seen & short,
            "moving_hidden_long": ~static & ~seen & ~short, "hidden_pooled": ~truth.visible & given_frames(truth)}


def apd(pred, world, mask, depth, truth):
    if not mask.any():
        return float("nan")
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
    m = t(mask).bool()
    per_px = metres_per_px(t(depth), resize_intrinsics(t(truth.intrinsics), truth.size))
    hits = within((t(pred) - t(world)).pow(2).sum(-1), per_px)
    return torch.stack([(h & m).sum() / m.sum().clamp(min=1) for h in hits]).mean().item()


def score(pred, truth):
    if pred.shape != truth.tracks.shape:
        raise ValueError(f"prediction {pred.shape}, truth {truth.tracks.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("the prediction has NaN or inf")
    world = to_first_camera(truth.tracks, truth.world_to_cam)
    scale = median_scale(pred, world, truth.visible & given_frames(truth))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"no median scale: {scale}")
    z = np.abs(truth.tracks[..., 2])
    reach = np.where(truth.visible & given_frames(truth), z, np.linalg.norm(truth.tracks, axis=-1))
    out = {}
    for name, mask in masks(truth, world).items():
        out[name] = apd(pred * scale, world, mask, z if name in OFFICIAL else reach, truth)
        out[f"{name}_n"] = int(mask.sum())
    return out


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
    for name in MASKS:
        diff = [per_clip[c][name] - ref_per_clip[c][name] for c in per_clip]
        gap, pm = mean(diff), spread(diff)
        out[name] = (gap, pm, "within +-" if not abs(gap) > pm else ("better" if gap > 0 else "worse"))
    return out


def summary(per_clip):
    return {name: (mean([c[name] for c in per_clip]), spread([c[name] for c in per_clip]), sum(c[f"{name}_n"] for c in per_clip))
            for name in MASKS}


def header():
    return f"{'':36}" + "".join(f"{name:>{WIDTH}}" for name in MASKS)


def table(rows):
    lines = [header()]
    for label, s in rows.items():
        lines.append(f"{label:36}" + "".join(f"{f'{s[n][0]:.3f}+-{s[n][1]:.3f} n={s[n][2]}':>{WIDTH}}" for n in MASKS))
    return "\n".join(lines)


def gaps(rows):
    lines = [header()]
    for label, g in rows.items():
        lines.append(f"{label:36}" + "".join(f"{f'{g[n][0]:+.3f}+-{g[n][1]:.3f} {g[n][2]}':>{WIDTH}}" for n in MASKS))
    return "\n".join(lines)
