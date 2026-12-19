# stage 1 and its ceilings: each frame, find gives each tracked object its mask and starts new ones; correct (refined), or Pi4's flow from a keyframe then ICP to the shape (keyframe), fixes each body's pose, constant speed when too few points
import argparse
import json
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch
import trimesh

from genpoint3d.data.clips import keep_settings, load, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.model.fourd.finder import OUT, OVERLAP, Find, saved_flow
from genpoint3d.model.fourd.data import COLOURED, SavedFlows, padded, pi4_size
from genpoint3d.model.fourd.correct import Correct
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
GLIMPSE = 64
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
REFERENCES = {"true": ("true_seen", "true_bridged", "keyframe", "looked", "refined"), "estimated": ("refined",)}
REANCHOR_DEG = 30
NEAR = 0.08
ICP_STEPS = 10
OUTLIER = 3.0
SEARCH = 6
HYPOTHESES = 128
INLIER = 0.05
FRONT = 0.1


def lift(xy, t, clip):
    z = clip.depth[t, xy[:, 1].astype(int), xy[:, 0].astype(int)]
    cam = np.concatenate([xy + 0.5, np.ones((len(xy), 1))], 1) @ np.linalg.inv(clip.intrinsics).T * z[:, None]
    return transform(cam, np.linalg.inv(clip.world_to_cam[t])), np.isfinite(z) & (z > 0)


def move(src, dst):
    R, ms, md, _ = kabsch(torch.ones(1, len(src), dtype=torch.float64), torch.from_numpy(src)[None], torch.from_numpy(dst)[None])
    out = np.eye(4)
    out[:3, :3] = R[0].numpy()
    out[:3, 3] = md[0].numpy() - out[:3, :3] @ ms[0].numpy()
    return out


def matches(on_a, on_t, a, t, flow, seen, clip, scale):
    H, W = flow.shape[:2]
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE].reshape(2, -1)
    src = np.stack([u, v], 1) * scale
    cell = lambda xy: (xy * np.array(on_a.shape[::-1]) / np.array(clip.frames.shape[1:3][::-1])).astype(int)
    on = on_a[tuple(cell(src).T[::-1])]
    dst = (flow[v, u] + 0.5) * scale - 0.5
    inside = (dst >= 0).all(1) & (dst < np.array(clip.frames.shape[1:3][::-1]) - 1).all(1)
    dst = np.where(inside[:, None], dst, 0)
    keep = on & inside & (seen[v, u] >= VISIBLE)
    if on_t is not None:
        keep &= on_t[tuple(cell(dst).T[::-1])]
    a_world, a_ok = lift(src[keep], a, clip)
    t_world, t_ok = lift(dst[keep], t, clip)
    ok = a_ok & t_ok
    return a_world[ok], t_world[ok]


def fitted_to_shape(shape, seen, guess):
    tree = cKDTree(shape)
    pose = guess
    for _ in range(ICP_STEPS):
        inverse = np.linalg.inv(pose)
        distance, nearest = tree.query(seen @ inverse[:3, :3].T + inverse[:3, 3])
        close = distance <= OUTLIER * max(np.median(distance), 1e-3)
        pose = move(shape[nearest[close]], seen[close])
    return pose


def projected(points, t, clip):
    cam = transform(points, clip.world_to_cam[t])
    xy = cam[:, :2] / np.maximum(cam[:, 2:], 1e-6) * clip.intrinsics[[0, 1], [0, 1]] + clip.intrinsics[:2, 2]
    H, W = clip.frames.shape[1:3]
    inside = (cam[:, 2] > 0) & (xy >= 0).all(1) & (xy < [W - 1, H - 1]).all(1)
    return np.where(inside[:, None], xy, 0), cam[:, 2], inside


def looks_at(looks, xy, clip):
    h, w = looks.shape[1:]
    H, W = clip.frames.shape[1:3]
    u = np.clip((xy[:, 0] * w / W).astype(int), 0, w - 1)
    v = np.clip((xy[:, 1] * h / H).astype(int), 0, h - 1)
    f = np.asarray(looks[:, v, u], np.float32).T
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)


def found(looks, stored, xy, clip):
    h, w = looks.shape[1:]
    H, W = clip.frames.shape[1:3]
    du, dv = np.meshgrid(np.arange(-SEARCH, SEARCH + 1), np.arange(-SEARCH, SEARCH + 1))
    u = np.clip((xy[:, 0] * w / W).astype(int)[:, None] + du.ravel(), 0, w - 1)
    v = np.clip((xy[:, 1] * h / H).astype(int)[:, None] + dv.ravel(), 0, h - 1)
    f = np.asarray(looks[:, v, u], np.float32).transpose(1, 2, 0)
    f /= np.maximum(np.linalg.norm(f, axis=2, keepdims=True), 1e-6)
    best = np.einsum("nkc,nc->nk", f, stored).argmax(1)
    rows = np.arange(len(xy))
    return np.stack([(u[rows, best] + 0.5) * W / w - 0.5, (v[rows, best] + 0.5) * H / h - 0.5], 1)


def ransac(src, dst, threshold, rng):
    picks = rng.integers(0, len(src), (HYPOTHESES, 3))
    a, b = src[picks], dst[picks]
    ca, cb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.einsum("hni,hnj->hij", a - ca, b - cb))
    flip = np.sign(np.linalg.det(np.einsum("hij,hjk->hik", U, Vt)))
    Vt[:, -1] *= flip[:, None]
    R = np.einsum("hij,hjk->hki", U, Vt)
    shift = cb[:, 0] - np.einsum("hij,hj->hi", R, ca[:, 0])
    gap = np.linalg.norm(np.einsum("hij,nj->hni", R, src) + shift[:, None] - dst, axis=2)
    inliers = gap < threshold
    best = inliers[inliers.sum(1).argmax()]
    return move(src[best], dst[best]), best.mean()


def observed(on_t, t, clip):
    H, W = clip.frames.shape[1:3]
    v, u = np.mgrid[0:H:2 * STRIDE, 0:W:2 * STRIDE].reshape(2, -1)
    on = on_t[(v * on_t.shape[0] // H, u * on_t.shape[1] // W)]
    points, ok = lift(np.stack([u[on], v[on]], 1).astype(np.float64), t, clip)
    return points[ok]


def cell_points(clip, shape):
    gh, gw = shape
    H, W = clip.frames.shape[1:3]
    v, u = np.mgrid[0:gh, 0:gw].reshape(2, -1)
    xy = np.stack([(u + 0.5) * W / gw, (v + 0.5) * H / gh], 1)
    return [lift(xy, t, clip) for t in range(len(clip.frames))]


def near(tree, radius, poses, cells):
    points, ok = cells
    hit = np.zeros(len(points), bool)
    for pose in poses:
        hit |= tree.query((points - pose[:3, 3]) @ pose[:3, :3], distance_upper_bound=NEAR * radius)[0] < NEAR * radius
    return hit & ok


def turned(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))


def bridged(motions, seen, anchor, T):
    poses = coasted(motions, seen, anchor, T)
    known = [t for t in range(anchor, T) if t == anchor or seen[t]]
    for t0, t1 in zip(known, known[1:]):
        if t1 - t0 > 1:
            ends = Rotation.from_matrix(np.stack([motions[t0][:3, :3], motions[t1][:3, :3]]))
            for t in range(t0 + 1, t1):
                w = (t - t0) / (t1 - t0)
                poses[t][:3, :3] = Slerp([0, 1], ends)([w]).as_matrix()[0]
                poses[t][:3, 3] = (1 - w) * motions[t0][:3, 3] + w * motions[t1][:3, 3]
    return poses


def coasted(motions, seen, anchor, T):
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    for t in range(anchor + 1, T):
        poses[t] = motions[t].copy() if seen[t] else step @ poses[t - 1]
        step = poses[t] @ np.linalg.inv(poses[t - 1])
    return poses


def body_poses(anchor, T, reference, shape, motions, scene, start, refine):
    clip = scene.clip
    tree = cKDTree(shape)
    centre = shape.mean(0, keepdims=True)
    radius = np.linalg.norm(shape - centre, axis=1).max()
    window = lambda candidates, t: near(tree, radius, candidates, scene.cells[t]).reshape(start.shape)
    if reference in ("true_seen", "true_bridged"):
        seen = {}
        for t in range(anchor + 1, T):
            seen[t] = len(observed((yield window([motions[t]], t)), t, clip)) >= MIN_POINTS
        poses = (coasted if reference == "true_seen" else bridged)(motions, seen, anchor, T)
        return np.stack([poses.get(t, np.eye(4)) for t in range(T)])
    own = np.zeros((T, *start.shape), bool)
    own[anchor] = start
    pair = lambda a, t: matches(own[a], None, a, t, *scene.flows[(a, t)], clip, scene.scale)
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    key = anchor
    stored = np.zeros((len(shape), scene.looks.shape[1]), np.float32)
    has = np.zeros(len(shape), bool)
    rng = np.random.default_rng(0)

    def facing(pose, t):
        xy, z, inside = projected(transform(shape, pose), t, clip)
        depth = clip.depth[t, xy[:, 1].astype(int), xy[:, 0].astype(int)]
        return xy, inside & (depth > 0) & (z <= depth + FRONT * radius)

    def remember(pose, t, mask):
        xy, front = facing(pose, t)
        on = mask[(xy[:, 1] * mask.shape[0] / clip.frames.shape[1]).astype(int), (xy[:, 0] * mask.shape[1] / clip.frames.shape[2]).astype(int)]
        write = front & on
        stored[write], has[write] = looks_at(scene.looks[t], xy[write], clip), True
    if reference == "looked":
        remember(np.eye(4), anchor, start)
    for t in range(anchor + 1, T):
        coasting = step @ poses[t - 1]
        src, dst = pair(key, t)
        keyed = ransac(transform(src, np.linalg.inv(poses[key])), dst, INLIER * radius, rng)[0] if len(src) >= MIN_POINTS else coasting
        own[t] = yield window([motions[t]] if reference == "refined_true_window" else [coasting, keyed], t)
        seen = observed(own[t], t, clip)
        if len(seen) < MIN_POINTS:
            poses[t] = coasting
        elif reference in ("refined", "refined_true_window"):
            poses[t] = refine([poses[t - 1], coasting], t, own[t])
            if len(seen) < GLIMPSE and np.linalg.norm(transform(centre, poses[t]) - transform(centre, coasting)) > radius:
                poses[t] = coasting
        elif reference == "looked":
            xy, front = facing(coasting, t)
            use = front & has
            guess, share = coasting, 0.0
            if use.sum() >= MIN_POINTS:
                dst, ok = lift(found(scene.looks[t], stored[use], xy[use], clip), t, clip)
                if ok.sum() >= MIN_POINTS:
                    guess, share = ransac(shape[use][ok], dst[ok], INLIER * radius, rng)
            poses[t] = fitted_to_shape(shape, seen, guess)
            if share > 0.5:
                remember(poses[t], t, window([poses[t]], t) & own[t])
        elif reference == "icp_from_truth":
            poses[t] = fitted_to_shape(shape, seen, motions[t])
        else:
            src, dst = matches(own[key], own[t], key, t, *scene.flows[(key, t)], clip, scene.scale)
            if reference == "three_starts":
                starts = [coasting]
                for a in {key, t - 1}:
                    pa, pt = matches(own[a], own[t], a, t, *scene.flows[(a, t)], clip, scene.scale)
                    if len(pa) >= MIN_POINTS:
                        starts.append(ransac(transform(pa, np.linalg.inv(poses[a])), pt, INLIER * radius, rng)[0])
                fits = [fitted_to_shape(shape, seen, g) for g in starts]
                gaps = [np.median(cKDTree(transform(shape, f)).query(seen)[0]) for f in fits]
                poses[t] = fits[int(np.argmin(gaps))]
            elif len(src) < MIN_POINTS:
                flowed = coasting
            elif reference == "keyframe_ransac":
                flowed = ransac(transform(src, np.linalg.inv(poses[key])), dst, INLIER * radius, rng)[0]
            else:
                flowed = move(src, dst) @ poses[key]
            if reference != "three_starts":
                poses[t] = flowed if reference == "flow_only" else fitted_to_shape(shape, seen, flowed)
        own[t] = window([poses[t]], t)
        if len(observed(own[t], t, clip)) >= MIN_POINTS and turned(poses[key], poses[t]) > REANCHOR_DEG:
            key = t
        step = poses[t] @ np.linalg.inv(poses[t - 1])
    return np.stack([poses.get(t, np.eye(4)) for t in range(T)])


def started_object(start, t, raw_labels, true_poses, clip):
    b = int(np.bincount(raw_labels[t][start]).argmax())
    if b == 0 or len(observed(start, t, clip)) < MIN_POINTS:
        return None
    return SimpleNamespace(start=start, anchor=t, body=b, fit=true_poses[b - 1, t], motions=true_poses[b - 1] @ np.linalg.inv(true_poses[b - 1, t]))


def tracked(reference, scene, find, raw_labels, surface, true_poses, refine):
    T = len(scene.clip.frames)
    objects, unmatched, repeated = [], 0, 0

    def advance(o, mask):
        try:
            o.expected = o.run.send(mask)
        except StopIteration as done:
            o.expected, o.poses = None, done.value
    for t in range(T):
        waiting = [o for o in objects if o.expected is not None]
        shown = [o for o in waiting if o.expected.any()]
        expected = [o.expected for o in shown]
        masks, new = find(t, expected)
        for o in waiting:
            o.found = np.zeros_like(o.expected)
        for o, mask in zip(shown, masks):
            o.found = mask
        for o in waiting:
            o.seen += o.found.sum()
            advance(o, o.found)
        for start in new:
            if any((start & e).sum() > start.sum() / 2 for e in expected):
                repeated += 1
                continue
            o = started_object(start, t, raw_labels, true_poses, scene.clip)
            if o is None:
                unmatched += 1
                continue
            o.shape = transform(surface[o.body - 1], o.fit)
            fitted = lambda starts, t, mask, o=o: refine(o.body, [s @ o.fit for s in starts], t, scene.clip, mask, t - o.anchor + 1) @ np.linalg.inv(o.fit)
            o.run = body_poses(t, T, reference, o.shape, o.motions, scene, start, fitted)
            o.seen = start.sum()
            objects.append(o)
            advance(o, None)
        dropped = set()
        for a, b in combinations([o for o in objects if o.expected is not None and o.expected.any()], 2):
            if not {id(a), id(b)} & dropped and (a.expected & b.expected).sum() > OVERLAP * (a.expected | b.expected).sum():
                dropped.add(id(min(a, b, key=lambda o: o.seen)))
        objects = [o for o in objects if id(o) not in dropped]
        repeated += len(dropped)
    return objects, unmatched, repeated


def owners(objects, poses, points, at):
    owner = np.full(len(points), -1)
    best = np.full(len(points), np.inf)
    for i, o in enumerate(objects):
        radius = np.linalg.norm(o.shape - o.shape.mean(0), axis=1).max()
        back = np.linalg.inv(poses[i][at])
        local = np.einsum("nij,nj->ni", back[:, :3, :3], points) + back[:, :3, 3]
        gap = cKDTree(o.shape).query(local)[0] / radius
        closer = (gap < NEAR) & (gap < best)
        owner[closer], best[closer] = i, gap[closer]
    return owner


def newest(folder):
    ages = sorted(int(f.name) for f in folder.iterdir() if f.is_dir())
    return folder / str(ages[-1]) if ages else folder


def shape_points(folder, meshes_path, count):
    saved = np.load(meshes_path)
    points = []
    for asset, scale, turn in zip(saved["asset"], saved["scale"].astype(np.float64), saved["turn"].astype(np.float64)):
        mesh = np.load(folder / f"{asset}.npz")
        if "faces" in mesh:
            points.append(trimesh.sample.sample_surface(trimesh.Trimesh(mesh["vertices"] * scale @ turn.T, mesh["faces"], process=False), count, seed=0)[0])
        else:
            points.append(np.random.default_rng(0).choice(mesh["vertices"], count) * scale @ turn.T)
    return np.stack(points)


def fitted_clip(job):
    path, args = job
    torch.set_num_threads(1)
    clip, truth = load(path, args.inputs, "tracking")
    raw_labels = np.load(args.cache / f"{clip.name}.labels.npy")
    find = Find(args.finder, args.cache, clip.name)
    refine = Correct(args.cache / f"{clip.name}.meshes.npz", args.correct, args.shapes / clip.name if args.shapes_by_clip else args.shapes) if {"refined", "refined_true_window"} & set(args.only or REFERENCES[args.inputs]) else None
    surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
    if args.shapes_by_clip:
        surface = shape_points(newest(args.shapes / clip.name), args.cache / f"{clip.name}.meshes.npz", surface.shape[1])
    true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
    T = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, args.max_size)
    flows = SavedFlows(args.cache / f"{clip.name}.flows{args.max_size}all.npz")
    scene = SimpleNamespace(clip=clip, flows=flows, scale=W0 / W, cells=cell_points(clip, (OUT, OUT)), looks=np.load(args.cache / f"{clip.name}.looks{args.max_size}.npy", mmap_mode="r"))
    starts = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
    moving = [b + 1 for b in range(len(true_poses)) if turned(true_poses[b, 0], true_poses[b, -1]) > 1 or np.linalg.norm(true_poses[b, -1, :3, 3] - true_poses[b, 0, :3, 3]) > 0.01]
    lines = []
    for r in args.only or REFERENCES[args.inputs]:
        objects, unmatched, repeated = tracked(r, scene, find, raw_labels, surface, true_poses, refine)
        missed = len(set(moving) - {o.body for o in objects})
        poses = [o.poses for o in objects]
        poses.append(np.tile(np.eye(4), (T, 1, 1)))
        body = owners(objects, poses, starts, clip.query_t)
        bodies = np.arange(-1, len(objects))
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
        np.savez(args.out / r / f"{clip.name}.npz", tracks=pred, visible=vis, poses=np.array(poses[:-1]).reshape(-1, T, 4, 4), starts=np.array([o.anchor for o in objects]), bodies=np.array([o.body for o in objects]))
        (args.out / r / f"{clip.name}.json").write_text(json.dumps(s))
        lines.append(f"{clip.name} {r} {({k: round(v, 3) for k, v in s.items() if not k.endswith('_n')})} objects: {len(objects)}, new masks on a tracked object: {repeated}, found masks with no body: {unmatched}, moving bodies never started: {missed} of {len(moving)}")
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
    p.add_argument("--finder", type=Path, required=True)
    p.add_argument("--correct", type=Path, help="the trained refiner; none: FoundationPose's released one")
    p.add_argument("--shapes", type=Path, default=COLOURED, help="each asset's mesh with colours: the true ones, or decoded from its cube (decode.py)")
    p.add_argument("--shapes-by-clip", action="store_true", help="--shapes holds a folder for each clip, as build.py's shapes made from the frames; they also give the points each object owns. A clip folder may hold one folder per number of frames seen (1, 2, 4, ...): correct then draws the shape built from as many frames as the object has been seen in")
    args = p.parse_args()
    for r in args.only or REFERENCES[args.inputs]:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, {args.inputs} depth and camera; each frame the finder (Pi4 features, raw flow from the last frame, the window of each tracked object under its constant-speed and keyframe-flow poses) gives each tracked object its mask, and new masks start new objects; two objects whose windows overlap over half are one; each new object gets the true mesh of the body it overlaps most at its true pose in that frame (the stand-in for stage 3); "
                            f"refined: correct (correct.py) from the last pose, constant speed and the last turn at the mask's centre, the scorer keeps the best, constant speed under {MIN_POINTS} seen points; under {GLIMPSE} seen points a move over the object's radius from constant speed is not believed; refined_true_window: the same, with find told where each object is by its true pose; "
                            f"true_seen: the true pose when {MIN_POINTS} depth points are seen, else constant speed; true_bridged: hidden stretches between seen frames joined (slerp); points owned by the nearest object under its pose, else static; tracking mode")
    paths = split(args.data, "val")[: args.clips]
    for path in paths:
        saved_flow(args.cache, path.name)
    with get_context("spawn").Pool(args.workers) as pool:
        for lines in pool.imap_unordered(fitted_clip, [(path, args) for path in paths]):
            print("\n".join(lines), flush=True)
    for r in args.only or REFERENCES[args.inputs]:
        per = [json.loads(f.read_text()) for f in sorted((args.out / r).glob("*.json"))]
        print("mean", r, len(per), {k: round(float(np.mean([q[k] for q in per])), 3) for k in ("static", "moving_seen", "moving_hidden", "hidden_pooled")}, flush=True)


if __name__ == "__main__":
    main()
