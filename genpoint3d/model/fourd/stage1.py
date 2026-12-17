# stage 1: Pi4's flow fixes each body's pose with math, constant speed when too few points
import argparse
import json
from itertools import permutations, product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from pi4 import Pi4

from genpoint3d.data.clips import keep_settings, load, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.external.pi4.score_on_harness import padded, pi4_size
from genpoint3d.model.fourd.flows import SavedFlows, measured_flows
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
REFERENCES = {"true": ("anchor", "shape", "two_starts", "temporal", "joint", "oracle", "select", "select_oracle", "chained", "chained_select", "chained_oracle", "keyframe", "keyframe_scale", "multistart", "multistart_oracle", "dense_oracle", "learned", "true_start", "true_seen"), "estimated": ("anchor",)}
ICP_STEPS = 10
OUTLIER = 3.0
ORACLE_GAP = 0.05
CLEARLY_BETTER = 1.5
REANCHOR_DEG = 30
SCALE_RANGE = (0.5, 2.0)
FREE_SPACE_SLACK = 0.03
MULTISTART = ("multistart", "multistart_oracle", "dense_oracle", "learned")
CUBE_TURNS = [np.array(m) for m in {tuple(map(tuple, np.diag(signs) @ np.eye(3)[list(order)]))
              for order in permutations(range(3)) for signs in product((1, -1), repeat=3)}
              if np.linalg.det(np.array(m)) > 0]
DRIFT_FRAMES = (1, 6, 12, 23)


def lift(xy, t, clip):
    z = clip.depth[t, xy[:, 1].astype(int), xy[:, 0].astype(int)]
    cam = np.concatenate([xy + 0.5, np.ones((len(xy), 1))], 1) @ np.linalg.inv(clip.intrinsics).T * z[:, None]
    return transform(cam, np.linalg.inv(clip.world_to_cam[t])), np.isfinite(z) & (z > 0)


def move(src, dst, weight=None):
    weight = torch.ones(1, len(src), dtype=torch.float64) if weight is None else torch.from_numpy(weight)[None]
    R, ms, md, _ = kabsch(weight, torch.from_numpy(src)[None], torch.from_numpy(dst)[None])
    out = np.eye(4)
    out[:3, :3] = R[0].numpy()
    out[:3, 3] = md[0].numpy() - out[:3, :3] @ ms[0].numpy()
    return out


def matches(body, a, t, flow, seen, labels, clip, scale):
    H, W = flow.shape[:2]
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE].reshape(2, -1)
    src = np.stack([u, v], 1) * scale
    cell = lambda xy: (xy * np.array(labels.shape[1:][::-1]) / np.array(clip.frames.shape[1:3][::-1])).astype(int)
    on = labels[a][tuple(cell(src).T[::-1])] == body
    dst = (flow[v, u] + 0.5) * scale - 0.5
    inside = (dst >= 0).all(1) & (dst < np.array(clip.frames.shape[1:3][::-1]) - 1).all(1)
    dst = np.where(inside[:, None], dst, 0)
    keep = on & inside & (seen[v, u] >= VISIBLE) & (labels[t][tuple(cell(dst).T[::-1])] == body)
    a_world, a_ok = lift(src[keep], a, clip)
    t_world, t_ok = lift(dst[keep], t, clip)
    ok = a_ok & t_ok
    return a_world[ok], t_world[ok]


def interior(labels):
    edged = np.pad(labels, ((0, 0), (1, 1), (1, 1)), mode="edge")
    same = ((edged[:, :-2, 1:-1] == labels) & (edged[:, 2:, 1:-1] == labels)
            & (edged[:, 1:-1, :-2] == labels) & (edged[:, 1:-1, 2:] == labels))
    return np.where(same, labels, np.iinfo(labels.dtype).max)


def observed(body, t, labels, clip):
    H, W = clip.frames.shape[1:3]
    v, u = np.mgrid[0:H:2 * STRIDE, 0:W:2 * STRIDE].reshape(2, -1)
    on = labels[t][(v * labels.shape[1] // H, u * labels.shape[2] // W)] == body
    points, ok = lift(np.stack([u[on], v[on]], 1).astype(np.float64), t, clip)
    return points[ok]


def fitted_to_shape(shape, seen, guess):
    return fitted_many(shape, seen, [guess])[0]


def fitted_many(shape, seen, starts, fit_scale=False):
    tree = cKDTree(shape)
    poses = np.stack(starts)
    scale = np.ones(len(poses))
    for _ in range(ICP_STEPS):
        inverse = np.linalg.inv(poses)
        local = np.einsum("sij,nj->sni", inverse[:, :3, :3], seen) + inverse[:, None, :3, 3]
        distance, nearest = tree.query(local)
        close = distance <= OUTLIER * np.maximum(np.median(distance, 1, keepdims=True), 1e-3)
        R, ms, md, _ = kabsch(torch.from_numpy(close.astype(np.float64)), torch.from_numpy(shape[nearest]), torch.from_numpy(seen))
        R, ms, md = R.numpy(), ms.numpy(), md.numpy()
        if fit_scale:
            src, dst = shape[nearest] - ms[:, None], seen - md[:, None]
            scale = np.clip((close * (dst * np.einsum("sij,snj->sni", R, src)).sum(-1)).sum(1) / np.maximum((close * (src ** 2).sum(-1)).sum(1), 1e-12), *SCALE_RANGE)
        poses = np.tile(np.eye(4), (len(poses), 1, 1))
        poses[:, :3, :3] = scale[:, None, None] * R
        poses[:, :3, 3] = md - scale[:, None] * np.einsum("sij,sj->si", R, ms)
    rigid = poses.copy()
    rigid[:, :3, :3] /= scale[:, None, None]
    rigid[:, :3, 3] += (scale[:, None] - 1) * np.einsum("sij,j->si", rigid[:, :3, :3], shape.mean(0))
    return list(rigid)


def shape_gap(shape, seen, pose):
    return torch.cdist(torch.from_numpy(seen), torch.from_numpy(transform(shape, pose))).min(1)


def solved_jointly(shape, seen, src, dst, guess, seen_weight, flow_weight):
    pose = guess
    for _ in range(ICP_STEPS):
        distance, nearest = shape_gap(shape, seen, pose)
        w_seen = seen_weight(distance.numpy())
        w_flow = flow_weight(np.linalg.norm(transform(src, pose) - dst, axis=1))
        w = np.concatenate([w_seen / max(w_seen.sum(), 1e-9), w_flow / max(w_flow.sum(), 1e-9)])
        if w.sum() == 0:
            return pose
        pose = move(np.concatenate([shape[nearest.numpy()], src]), np.concatenate([seen, dst]), w)
    return pose


def huber(residual):
    c = OUTLIER * max(np.median(residual), 1e-3) if len(residual) else 1.0
    return np.minimum(1.0, c / np.maximum(residual, 1e-9))


def corrected(reference, shape, seen, src, dst, guess, motion):
    if reference == "shape":
        return fitted_to_shape(shape, seen, guess)
    if reference == "two_starts":
        fits = fitted_many(shape, seen, list(guess))
        return min(fits, key=lambda pose: float(shape_gap(shape, seen, pose).values.median()))
    if reference == "temporal":
        flow_fit, coasting_fit = (fitted_to_shape(shape, seen, g) for g in guess)
        gap = lambda pose: float(shape_gap(shape, seen, pose).values.median())
        return flow_fit if gap(coasting_fit) > CLEARLY_BETTER * gap(flow_fit) else coasting_fit
    if reference in ("chained", "keyframe"):
        return fitted_to_shape(shape, seen, guess)
    if reference == "keyframe_scale":
        return fitted_many(shape, seen, [guess], fit_scale=True)[0]
    if reference in ("select", "select_oracle", "chained_select", "chained_oracle"):
        fits = fitted_many(shape, seen, list(guess))
        radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
        if reference.endswith("oracle"):
            return min(fits, key=lambda pose: np.linalg.norm(transform(shape, pose) - transform(shape, motion), axis=1).mean())
        flow_gap = lambda pose: float(np.median(np.linalg.norm(transform(src, pose) - dst, axis=1))) if len(src) >= MIN_POINTS else 0.0
        return min(fits, key=lambda pose: (float(shape_gap(shape, seen, pose).values.median()) + flow_gap(pose)) / radius)
    if reference == "true_start":
        return fitted_to_shape(shape, seen, guess)
    start = fitted_to_shape(shape, seen, guess)
    if reference == "joint":
        return solved_jointly(shape, seen, src, dst, start, huber, huber)
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    inside = (shape_gap(shape, seen, motion).values.numpy() < ORACLE_GAP * radius).astype(np.float64)
    agrees = (np.linalg.norm(transform(src, motion) - dst, axis=1) < ORACLE_GAP * radius).astype(np.float64)
    return solved_jointly(shape, seen, src, dst, start, lambda _: inside, lambda _: agrees)


def body_pairs(body, anchor, T, flows, labels, clip, scale):
    return {t: (*matches(body, anchor, t, *flows[(anchor, t)], labels, clip, scale), observed(body, t, labels, clip),
                *matches(body, t - 1, t, *flows[(t - 1, t)], labels, clip, scale)) for t in range(anchor + 1, T)}


def icosphere_turns(views=42, spins=6):
    golden = (1 + 5 ** 0.5) / 2
    corners = np.array([(-1, golden, 0), (1, golden, 0), (-1, -golden, 0), (1, -golden, 0), (0, -1, golden), (0, 1, golden),
                        (0, -1, -golden), (0, 1, -golden), (golden, 0, -1), (golden, 0, 1), (-golden, 0, -1), (-golden, 0, 1)], float)
    edges = {(i, j) for i in range(12) for j in range(i + 1, 12) if np.isclose(np.linalg.norm(corners[i] - corners[j]), 2)}
    points = np.concatenate([corners, [(corners[i] + corners[j]) / 2 for i, j in edges]])[:views]
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    out = []
    for z in points:
        x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
        x /= np.linalg.norm(x)
        view = np.stack([x, np.cross(z, x), z], 1)
        for spin in np.arange(spins) * 2 * np.pi / spins:
            c, s = np.cos(spin), np.sin(spin)
            out.append(view @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return out


DENSE_TURNS = icosphere_turns()


def turned_about(shape, pose, turns):
    centre = transform(shape, pose).mean(0)
    out = []
    for turn in turns:
        about = np.eye(4)
        about[:3, :3] = turn
        about[:3, 3] = centre - turn @ centre
        out.append(about @ pose)
    return out


def fit_error(fit, truth, shape):
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    return np.linalg.norm(transform(shape, fit) - transform(shape, truth), axis=1).mean() / radius


def pair_gap(pose, pairs):
    src, dst, at = pairs
    return np.linalg.norm(transform(src, pose @ np.linalg.inv(at)) - dst, axis=1) if len(src) else np.zeros(0)


def fit_features(fits, shape, seen, key_pairs, last_pairs, key_guess, view):
    K, world_to_cam, depth, inside_body = view
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    last = last_pairs[2]
    rows = []
    for fit in fits:
        gap = shape_gap(shape, seen, fit).values.numpy() / radius
        key_gap, last_gap = pair_gap(fit, key_pairs) / radius, pair_gap(fit, last_pairs) / radius
        cam = transform(transform(shape, fit), world_to_cam)
        xy = cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
        H, W = depth.shape
        shown = (cam[:, 2] > 0) & (xy >= 0).all(1) & (xy < [W, H]).all(1)
        px = xy[shown].astype(int)
        z, measured = cam[shown, 2], depth[px[:, 1], px[:, 0]]
        front = z < measured * (1 - FREE_SPACE_SLACK)
        visible = z <= measured * (1 + FREE_SPACE_SLACK)
        rows.append([np.median(gap), np.percentile(gap, 90),
                     np.median(key_gap) if len(key_gap) else 0.0, float(len(key_gap) > 0),
                     np.median(last_gap) if len(last_gap) else 0.0, float(len(last_gap) > 0),
                     front.mean() if len(z) else 0.0, (~inside_body(px[visible])).mean() if visible.any() else 0.0,
                     turned(last, fit) / 180, np.linalg.norm(fit[:3, 3] - last[:3, 3]) / radius,
                     turned(key_guess, fit) / 180, np.linalg.norm(fit[:3, 3] - key_guess[:3, 3]) / radius,
                     np.log1p(len(seen)), np.log1p(len(key_gap)), np.log1p(len(last_gap))])
    return np.array(rows, np.float32)


def view_of(clip, labels, body, t):
    H, W = clip.depth.shape[1:]
    return clip.intrinsics, clip.world_to_cam[t], clip.depth[t], lambda px: labels[t][px[:, 1] * labels.shape[1] // H, px[:, 0] * labels.shape[2] // W] == body


def load_picker(path):
    from genpoint3d.model.fourd.stage2 import Picker
    model = Picker()
    model.load_state_dict(torch.load(path))
    model.eval()
    return lambda features: int(model(torch.from_numpy(features)[None])[0].argmax())


def picked(reference, features, errors, picker):
    if reference.endswith("oracle"):
        return int(np.argmin(errors))
    if reference == "multistart":
        return int(np.argmin(features[:, 0] + features[:, 2] + features[:, 6] + features[:, 7]))
    return picker(features)


def turned(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))


def body_poses(anchor, T, reference, pairs, shape, motions, match, view=None, picker=None, log=None):
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    key = anchor
    for t in range(anchor + 1, T):
        src, dst, seen, src_last, dst_last = pairs[t]
        coasting = step @ poses[t - 1]
        guess = move(src, dst) if len(src) >= MIN_POINTS else coasting
        chained = move(src_last, dst_last) @ poses[t - 1] if len(src_last) >= MIN_POINTS else coasting
        if (reference in ("keyframe", "keyframe_scale") or reference in MULTISTART) and key != anchor:
            src_key, dst_key = match(key, t)
            guess = move(src_key, dst_key) @ poses[key] if len(src_key) >= MIN_POINTS else coasting
        if reference == "true_seen":
            guess = motions[t] if len(seen) >= MIN_POINTS else coasting
        elif reference != "anchor" and shape is not None and len(seen) >= MIN_POINTS:
            start = {"two_starts": (guess, coasting), "temporal": (guess, coasting), "true_start": motions[t],
                     "select": (guess, coasting, poses[t - 1]), "select_oracle": (guess, coasting, poses[t - 1]),
                     "chained": chained, "keyframe": guess, "keyframe_scale": guess, "chained_select": (guess, chained), "chained_oracle": (guess, chained)}.get(reference, guess)
            if reference in MULTISTART:
                src_key, dst_key = (src, dst) if key == anchor else match(key, t)
                fits = fitted_many(shape, seen, [guess, chained, *turned_about(shape, poses[t - 1], DENSE_TURNS if reference == "dense_oracle" else CUBE_TURNS)])
                features = fit_features(fits, shape, seen, (src_key, dst_key, poses[key]), (src_last, dst_last, poses[t - 1]), guess, view(t))
                errors = np.array([fit_error(fit, motions[t], shape) for fit in fits])
                if log is not None:
                    log.append((t, features, errors))
                guess = fits[picked(reference, features, errors, picker)]
            else:
                guess = corrected(reference, shape, seen, src, dst, start, motions[t])
        poses[t] = guess
        step = poses[t] @ np.linalg.inv(poses[t - 1])
        if (reference in ("keyframe", "keyframe_scale") or reference in MULTISTART) and shape is not None and len(seen) >= MIN_POINTS and turned(poses[key], poses[t]) > REANCHOR_DEG:
            key = t
    return np.stack([poses.get(t, np.eye(4)) for t in range(T)])


def body_shape(kind, body, anchor, surface, true_poses, labels, clip):
    if body == 0:
        return None
    if kind == "true":
        return transform(surface[body - 1], true_poses[body - 1, anchor])
    seen = observed(body, anchor, labels, clip)
    return seen if len(seen) >= MIN_POINTS else None


def scaled(shape, factor):
    return None if shape is None else shape.mean(0) + factor * (shape - shape.mean(0))


def clip_setup(clip, truth):
    body = truth.segment[truth.points]
    return body, np.unique(body), {b: int(clip.query_t[body == b].min()) for b in np.unique(body)}


def flows_made(args, paths):
    model = None
    for clip, truth in stream(paths, args.inputs, "tracking"):
        saved = args.cache / f"{clip.name}.flows{args.max_size}all.npz"
        if not saved.exists():
            model = model or Pi4.from_pretrained("yyfz233/Pi4").cuda()
            np.savez(saved, **measured_flows(model, clip.frames, range(len(clip.frames) - 1), args.max_size))


def fitted_clip(job):
    path, args = job
    torch.set_num_threads(1)
    clip, truth = load(path, args.inputs, "tracking")
    raw_labels = np.load(args.cache / f"{clip.name}.labels.npy")
    labels = interior(raw_labels)
    picker = load_picker(args.picker) if args.picker else None
    surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
    true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
    T = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, args.max_size)
    body, bodies, anchors = clip_setup(clip, truth)
    flows = SavedFlows(args.cache / f"{clip.name}.flows{args.max_size}all.npz")
    pairs = {b: body_pairs(b, anchors[b], T, flows, labels, clip, W0 / W) for b in bodies}
    starts = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
    shapes = {b: scaled(body_shape(args.shape, b, anchors[b], surface, true_poses, labels, clip), args.shape_scale) for b in bodies}
    motions = {b: true_poses[b - 1] @ np.linalg.inv(true_poses[b - 1, anchors[b]]) if b > 0 else np.broadcast_to(np.eye(4), (T, 4, 4)) for b in bodies}
    lines = []
    for r in args.only or REFERENCES[args.inputs]:
        poses = {b: body_poses(anchors[b], T, r, pairs[b], shapes[b], motions[b],
                               lambda a, t, b=b: matches(b, a, t, *flows[(a, t)], labels, clip, W0 / W),
                               lambda t, b=b: view_of(clip, raw_labels, b, t), picker) for b in bodies}
        world = np.empty((T, len(body), 3))
        for b in bodies:
            n = body == b
            back = np.linalg.inv(poses[b][clip.query_t[n]])
            local = np.einsum("nij,nj->ni", back[:, :3, :3], starts[n]) + back[:, :3, 3]
            world[:, n] = np.einsum("tij,nj->tni", poses[b][:, :3, :3], local) + poses[b][:, None, :3, 3]
        cam = np.einsum("tij,tnj->tni", clip.world_to_cam[:T, :3, :3], world) + clip.world_to_cam[:T, None, :3, 3]
        xy = cam[..., :2] / cam[..., 2:] * clip.intrinsics[[0, 1], [0, 1]] + clip.intrinsics[:2, 2]
        inside = (cam[..., 2] > 0) & (xy >= 0).all(-1) & (xy < [W0, H0]).all(-1)
        px = np.where(inside[..., None], xy, 0).astype(int)
        depth = clip.depth[np.arange(T)[:, None], px[..., 1], px[..., 0]]
        visible = inside & (cam[..., 2] <= depth * DEPTH_SLACK)
        pred, vis = padded(transform(world, clip.world_to_cam[0]), visible, clip.length)
        s = score(pred, vis, clip.world_to_cam, truth, args.inputs, False)
        if args.inputs == "true":
            s["drift"] = drift(poses, anchors, true_poses, surface)
        np.savez(args.out / r / f"{clip.name}.npz", tracks=pred, visible=vis, poses=np.stack([poses[b] for b in bodies]), bodies=bodies)
        (args.out / r / f"{clip.name}.json").write_text(json.dumps(s))
        lines.append(f"{clip.name} {r} {({k: round(v, 3) for k, v in s.items() if not k.endswith('_n') and k != 'drift'})}")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--max-size", type=int, default=384)
    p.add_argument("--inputs", choices=tuple(REFERENCES), default="true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--shape", choices=("true", "seen"), default="true")
    p.add_argument("--shape-scale", type=float, default=1.0)
    p.add_argument("--picker", type=Path)
    args = p.parse_args()
    for r in args.only or REFERENCES[args.inputs]:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, {args.inputs} depth and camera, true masks eroded by one cell; shape {args.shape} (the true surface, or the depth points seen at the first-seen frame) scaled {args.shape_scale} about its centre; "
                            f"each body's pose by Kabsch on flow matches from its first-seen frame (anchor), then ICP of the seen depth points "
                            f"to the body's true surface from that guess (shape), or from that guess and constant speed, closer fit kept (two_starts), the constant-speed fit unless its gap is over {CLEARLY_BETTER}x the flow fit's (temporal), then a joint solve of depth and flow pairs, each kind weighted equally, Huber at 3x median (joint), or with weights 1 where the true pose puts the pair within {ORACLE_GAP} radius (oracle); select is ICP from the flow fit, constant speed and the last pose, the one with the least median depth gap plus flow gap kept, select_oracle the one closest to the true pose; chained is ICP from the t-1 flow fit after the last pose, chained_select picks between it and the anchor fit by the same gap, chained_oracle by the true pose; keyframe fits the flow from the last keyframe after its pose, a new keyframe once the pose has turned {REANCHOR_DEG} deg from it, keyframe_scale fitting the shape's scale too (Umeyama); multistart adds the 24 cube turns of the last pose about its centre as starts, picked by depth gap plus keyframe flow gap plus free-space and off-mask shares, learned by the picker net, multistart_oracle by the true pose, dense_oracle with FoundationPose's 42 icosphere views x 6 spins in place of the cube turns; flows from every frame; true_start is ICP started from the true pose; true_seen is the true pose whenever {MIN_POINTS} depth points are seen, "
                            f"constant speed under {MIN_POINTS} matches; tracking mode")
    paths = split(args.data, "val")[: args.clips]
    flows_made(args, paths)
    with Pool(args.workers) as pool:
        for lines in pool.imap_unordered(fitted_clip, [(path, args) for path in paths]):
            print("\n".join(lines), flush=True)
    for r in args.only or REFERENCES[args.inputs]:
        per = [json.loads(f.read_text()) for f in sorted((args.out / r).glob("*.json"))]
        print("mean", r, len(per), {k: round(float(np.mean([q[k] for q in per])), 3) for k in ("static", "moving_seen", "moving_hidden", "hidden_pooled")}, flush=True)


def drift(poses, anchors, true_poses, surface):
    out = {"still": {t: [] for t in DRIFT_FRAMES}, "moving": {t: [] for t in DRIFT_FRAMES}}
    for b, pose in poses.items():
        if b == 0:
            continue
        path = true_poses[b - 1, :, :3, 3]
        kind = "still" if np.linalg.norm(path - path[anchors[b]], axis=-1).max() < 0.01 else "moving"
        radius = np.linalg.norm(surface[b - 1], axis=-1).max()
        for t in DRIFT_FRAMES:
            if anchors[b] < t < len(pose):
                out[kind][t].append(np.linalg.norm(transform(path[anchors[b]][None], pose[t])[0] - path[t]) / radius)
    return {k: {t: round(float(np.mean(e)), 3) if e else None for t, e in v.items()} for k, v in out.items()}


if __name__ == "__main__":
    main()
