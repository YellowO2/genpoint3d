# stage 1: Pi4's flow fixes each body's pose with math, constant speed when too few points
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pi4 import Pi4

from genpoint3d.data.clips import keep_settings, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.external.pi4.score_on_harness import padded, pi4_size
from genpoint3d.model.fourd.flows import measured_flows, read_flows
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
REFERENCES = {"true": ("anchor", "shape", "two_starts", "joint", "oracle", "true_seen"), "estimated": ("anchor",)}
ICP_STEPS = 10
OUTLIER = 3.0
ORACLE_GAP = 0.05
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
    pose = guess
    for _ in range(ICP_STEPS):
        distance, nearest = torch.cdist(torch.from_numpy(seen), torch.from_numpy(transform(shape, pose))).min(1)
        close = (distance <= OUTLIER * distance.median().clamp_min(1e-3)).numpy()
        pose = move(shape[nearest.numpy()[close]], seen[close])
    return pose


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
        fits = [fitted_to_shape(shape, seen, g) for g in guess]
        return min(fits, key=lambda pose: float(shape_gap(shape, seen, pose).values.median()))
    start = fitted_to_shape(shape, seen, guess)
    if reference == "joint":
        return solved_jointly(shape, seen, src, dst, start, huber, huber)
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    inside = (shape_gap(shape, seen, motion).values.numpy() < ORACLE_GAP * radius).astype(np.float64)
    agrees = (np.linalg.norm(transform(src, motion) - dst, axis=1) < ORACLE_GAP * radius).astype(np.float64)
    return solved_jointly(shape, seen, src, dst, start, lambda _: inside, lambda _: agrees)


def body_poses(body, anchor, T, reference, flows, labels, clip, scale, shape, motions):
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    for t in range(anchor + 1, T):
        src, dst = matches(body, anchor, t, *flows[(anchor, t)], labels, clip, scale)
        coasting = step @ poses[t - 1]
        guess = move(src, dst) if len(src) >= MIN_POINTS else coasting
        if reference != "anchor":
            seen = observed(body, t, labels, clip)
            if reference == "true_seen":
                guess = motions[t] if len(seen) >= MIN_POINTS else coasting
            elif shape is not None and len(seen) >= MIN_POINTS:
                start = (guess, coasting) if reference == "two_starts" else guess
                guess = corrected(reference, shape, seen, src, dst, start, motions[t])
        poses[t] = guess
        step = poses[t] @ np.linalg.inv(poses[t - 1])
    return np.stack([poses.get(t, np.eye(4)) for t in range(T)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--max-size", type=int, default=384)
    p.add_argument("--inputs", choices=tuple(REFERENCES), default="true")
    args = p.parse_args()
    model = None
    for r in REFERENCES[args.inputs]:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, {args.inputs} depth and camera, true masks eroded by one cell; "
                            f"each body's pose by Kabsch on flow matches from its first-seen frame (anchor), then ICP of the seen depth points "
                            f"to the body's true surface from that guess (shape), or from that guess and constant speed, closer fit kept (two_starts), then a joint solve of depth and flow pairs, each kind weighted equally, Huber at 3x median (joint), or with weights 1 where the true pose puts the pair within {ORACLE_GAP} radius (oracle); true_seen is the true pose whenever {MIN_POINTS} depth points are seen, "
                            f"constant speed under {MIN_POINTS} matches; tracking mode")
    for clip, truth in stream(split(args.data, "val")[: args.clips], args.inputs, "tracking"):
        labels = interior(np.load(args.cache / f"{clip.name}.labels.npy"))
        surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
        true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
        T = len(clip.frames)
        H0, W0 = clip.frames.shape[1:3]
        W, H = pi4_size(H0, W0, args.max_size)
        body = truth.segment[truth.points]
        bodies = np.unique(body)
        anchors = {b: int(clip.query_t[body == b].min()) for b in bodies}
        saved = args.cache / f"{clip.name}.flows{args.max_size}.npz"
        if not saved.exists():
            model = model or Pi4.from_pretrained("yyfz233/Pi4").cuda()
            np.savez(saved, **measured_flows(model, clip.frames, anchors.values(), args.max_size))
        flows = read_flows(saved)
        scale = W0 / W
        starts = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
        shapes = {b: transform(surface[b - 1], true_poses[b - 1, anchors[b]]) if b > 0 else None for b in bodies}
        motions = {b: true_poses[b - 1] @ np.linalg.inv(true_poses[b - 1, anchors[b]]) if b > 0 else np.broadcast_to(np.eye(4), (T, 4, 4)) for b in bodies}
        for r in REFERENCES[args.inputs]:
            poses = {b: body_poses(b, anchors[b], T, r, flows, labels, clip, scale, shapes[b], motions[b]) for b in bodies}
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
            first = transform(world, clip.world_to_cam[0])
            pred, vis = padded(first, visible, clip.length)
            s = score(pred, vis, clip.world_to_cam, truth, args.inputs, False)
            if args.inputs == "true":
                s["drift"] = drift(poses, anchors, true_poses, surface)
            np.savez(args.out / r / f"{clip.name}.npz", tracks=pred, visible=vis, poses=np.stack([poses[b] for b in bodies]), bodies=bodies)
            (args.out / r / f"{clip.name}.json").write_text(json.dumps(s))
            print(clip.name, r, {k: v for k, v in s.items() if not k.endswith("_n")}, flush=True)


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
