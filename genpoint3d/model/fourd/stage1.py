# stage 1 and its ceilings: each frame, find gives each tracked object its mask and starts new ones; Pi4's flow from a keyframe and ICP to the mesh fix each body's pose, constant speed when too few points
import argparse
import json
from itertools import combinations, permutations, product
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch

from genpoint3d.data.clips import keep_settings, load, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.model.fourd.finder import OUT, OVERLAP, Find, saved_flow
from genpoint3d.model.fourd.data import SavedFlows, padded, pi4_size
from genpoint3d.model.fourd.parts import KEEP, FrameFeatures, Memory, sampled
from genpoint3d.model.fourd.correct import Correct
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
REFERENCES = {"true": ("anchor", "keyframe", "multistart", "multistart_oracle", "learned", "checked", "looked", "looked_oracle", "both_oracle", "matched", "matched_oracle", "true_start", "true_seen", "true_bridged", "refined"), "estimated": ("anchor",)}
ICP_STEPS = 10
OUTLIER = 3.0
REANCHOR_DEG = 30
FREE_SPACE_SLACK = 0.03
MULTISTART = ("multistart", "multistart_oracle", "learned", "checked", "looked", "looked_oracle", "both_oracle", "matched", "matched_oracle")
CUBE_TURNS = [np.array(m) for m in {tuple(map(tuple, np.diag(signs) @ np.eye(3)[list(order)]))
              for order in permutations(range(3)) for signs in product((1, -1), repeat=3)}
              if np.linalg.det(np.array(m)) > 0]
LOOKS_RIGHT = (0.058, 0.409, 0.557, 0.2)
NEAR = 0.08
LOOKING = ("looked", "looked_oracle", "both_oracle", "matched", "matched_oracle")
MATCHING = ("matched", "matched_oracle")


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


def observed(on_t, t, clip):
    H, W = clip.frames.shape[1:3]
    v, u = np.mgrid[0:H:2 * STRIDE, 0:W:2 * STRIDE].reshape(2, -1)
    on = on_t[(v * on_t.shape[0] // H, u * on_t.shape[1] // W)]
    points, ok = lift(np.stack([u[on], v[on]], 1).astype(np.float64), t, clip)
    return points[ok]


def fitted_to_shape(shape, seen, guess):
    return fitted_many(shape, seen, [guess])[0]


def fitted_many(shape, seen, starts):
    tree = cKDTree(shape)
    poses = np.stack(starts)
    for _ in range(ICP_STEPS):
        inverse = np.linalg.inv(poses)
        local = np.einsum("sij,nj->sni", inverse[:, :3, :3], seen) + inverse[:, None, :3, 3]
        distance, nearest = tree.query(local)
        close = distance <= OUTLIER * np.maximum(np.median(distance, 1, keepdims=True), 1e-3)
        R, ms, md, _ = kabsch(torch.from_numpy(close.astype(np.float64)), torch.from_numpy(shape[nearest]), torch.from_numpy(seen))
        poses = np.tile(np.eye(4), (len(poses), 1, 1))
        poses[:, :3, :3] = R.numpy()
        poses[:, :3, 3] = md.numpy() - (R @ ms[..., None])[..., 0].numpy()
    return list(poses)


def shape_gap(shape, seen, pose):
    return torch.cdist(torch.from_numpy(seen), torch.from_numpy(transform(shape, pose))).min(1)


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


def fit_features(fits, shape, seen, key_pairs, last_pairs, key_guess, view, colours):
    K, world_to_cam, depth, inside_body, _ = view
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    last = last_pairs[2]
    rows = []
    agree = looks(fits, shape, colours, seen, view)[:, 3]
    for fit, colour in zip(fits, agree):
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
                     np.log1p(len(seen)), np.log1p(len(key_gap)), np.log1p(len(last_gap)), colour])
    return np.array(rows, np.float32)


def view_of(clip, on_t, t):
    H, W = clip.depth.shape[1:]
    return (clip.intrinsics, clip.world_to_cam[t], clip.depth[t],
            lambda px: on_t[px[:, 1] * on_t.shape[0] // H, px[:, 0] * on_t.shape[1] // W], clip.frames[t])


def on_body(shape, pose, view):
    K, world_to_cam, depth, inside_body, _ = view
    cam = transform(transform(shape, pose), world_to_cam)
    xy = cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
    H, W = depth.shape
    index = np.flatnonzero((cam[:, 2] > 0) & (xy >= 0).all(1) & (xy < [W, H]).all(1))
    px = xy[index].astype(int)
    front = cam[index, 2] <= depth[px[:, 1], px[:, 0]] * (1 + FREE_SPACE_SLACK)
    index, xy = index[front], xy[index][front]
    keep = inside_body(xy.astype(int))
    return index[keep], xy[keep]


def pixels_of(points, view):
    K, world_to_cam = view[:2]
    cam = transform(points, world_to_cam)
    return cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]


def looks(fits, shape, colours, seen, view):
    K, world_to_cam, depth, inside_body, frame = view
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    tree = cKDTree(shape)
    rows = []
    for fit in fits:
        inverse = np.linalg.inv(fit)
        gap = tree.query(seen @ inverse[:3, :3].T + inverse[:3, 3])[0] / radius
        cam = transform(transform(shape, fit), world_to_cam)
        xy = cam[:, :2] / cam[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
        H, W = depth.shape
        shown = (cam[:, 2] > 0) & (xy >= 0).all(1) & (xy < [W, H]).all(1)
        px = xy[shown].astype(int)
        z, measured = cam[shown, 2], depth[px[:, 1], px[:, 0]]
        front = z < measured * (1 - FREE_SPACE_SLACK)
        visible = z <= measured * (1 + FREE_SPACE_SLACK)
        on_body = visible.copy()
        on_body[visible] = inside_body(px[visible])
        drawn = colours[shown][on_body].astype(np.float64)
        pixels = frame[px[on_body, 1], px[on_body, 0]].astype(np.float64)
        drawn, pixels = drawn - drawn.mean(0), pixels - pixels.mean(0)
        agree = (drawn * pixels).sum() / np.sqrt((drawn ** 2).sum() * (pixels ** 2).sum() + 1e-9) if on_body.sum() >= MIN_POINTS else -1.0
        rows.append((np.percentile(gap, 90), front.mean() if len(z) else 0.0,
                     1 - on_body.sum() / visible.sum() if visible.any() else 0.0, agree))
    return np.array(rows)


def looks_right(marks):
    return (marks[:, 0] < LOOKS_RIGHT[0]) & (marks[:, 1] < LOOKS_RIGHT[1]) & (marks[:, 2] < LOOKS_RIGHT[2]) & (marks[:, 3] >= LOOKS_RIGHT[3])


def load_picker(path):
    from genpoint3d.model.fourd.stage2 import Picker
    model = Picker()
    model.load_state_dict(torch.load(path))
    model.eval()
    return lambda features: int(model(torch.from_numpy(features)[None])[0].argmax())


def load_looker(path):
    from genpoint3d.model.fourd.stage2 import HISTORY, Looker, look_inputs
    model = Looker()
    model.load_state_dict(torch.load(path))
    model.eval()

    def looks_at(shape, poses, seen_frames, t):
        mean = shape.mean(0)
        radius = np.linalg.norm(shape - mean, axis=1).max()
        frames = ([seen_frames[0]] * HISTORY + seen_frames)[-HISTORY:]
        turns = np.stack([poses[f][:3, :3] for f in frames])
        centres = np.stack([poses[f][:3, :3] @ mean + poses[f][:3, 3] for f in frames]) / radius
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        with torch.no_grad():
            R, shift = model(look_inputs(f(turns), f(centres), f(frames[-1] - np.array(frames)), f(t - frames[-1])))
        out = []
        for turn, move in zip(R.double().numpy() @ turns[-1], shift.double().numpy()):
            guess = np.eye(4)
            guess[:3, :3] = turn
            guess[:3, 3] = (centres[-1] + move) * radius - turn @ mean
            out.append(guess)
        return out
    return looks_at


def picked(reference, features, errors, picker):
    if reference.endswith("_oracle"):
        return int(np.argmin(errors))
    if reference == "multistart":
        return int(np.argmin(features[:, 0] + features[:, 2] + features[:, 6] + features[:, 7]))
    return picker(features)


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


def body_poses(anchor, T, reference, shape, motions, scene, start, picker=None, log=None, colours=None, looker=None, crops=None, refine=None):
    if shape is None:
        return np.tile(np.eye(4), (T, 1, 1))
    clip = scene.clip
    tree = cKDTree(shape)
    radius = np.linalg.norm(shape - shape.mean(0), axis=1).max()
    window = lambda candidates, t: near(tree, radius, candidates, scene.cells[t]).reshape(start.shape)
    if reference in ("true_seen", "true_bridged"):
        seen = {}
        for t in range(anchor + 1, T):
            seen[t] = len(observed((yield window([motions[t]], t)), t, clip)) >= MIN_POINTS
        poses = (coasted if reference == "true_seen" else bridged)(motions, seen, anchor, T)
        return np.stack([poses.get(t, np.eye(4)) for t in range(T)])
    own = np.zeros((T, *start.shape), bool)
    own[anchor] = start
    pair = lambda a, t, on_t: matches(own[a], on_t, a, t, *scene.flows[(a, t)], clip, scene.scale)
    view = lambda t: view_of(clip, own[t], t)
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    key = anchor
    seen_frames = [anchor]
    memory = Memory(len(shape), 1024) if reference in MATCHING else None
    rng = np.random.default_rng(0)

    def remember(t):
        crop = crops(t)
        if crop is not None:
            index, xy = on_body(shape, poses[t], view(t))
            memory.write(index, sampled(crop, xy))
    if memory is not None:
        remember(anchor)
    for t in range(anchor + 1, T):
        coasting = step @ poses[t - 1]
        src, dst = pair(key, t, None)
        keyed = move(src, dst) @ poses[key] if len(src) >= MIN_POINTS else coasting
        looked = looker(shape, poses, seen_frames, t) if reference in LOOKING else []
        own[t] = yield window([coasting, keyed], t)
        seen = observed(own[t], t, clip)
        src_key, dst_key = pair(key, t, own[t])
        guess = move(src_key, dst_key) @ poses[key] if len(src_key) >= MIN_POINTS else coasting
        if reference == "refined":
            guess = refine([poses[t - 1], coasting], t, own[t]) if len(seen) >= MIN_POINTS else coasting
        elif reference != "anchor" and len(seen) >= MIN_POINTS:
            fitted = fitted_to_shape(shape, seen, guess) if reference == "checked" else None
            if fitted is not None and looks_right(looks([fitted], shape, colours, seen, view(t)))[0]:
                guess = fitted
            elif reference in MULTISTART:
                src_last, dst_last = pair(t - 1, t, own[t])
                chained = move(src_last, dst_last) @ poses[t - 1] if len(src_last) >= MIN_POINTS else coasting
                turns = turned_about(shape, poses[t - 1], CUBE_TURNS) if reference not in LOOKING or reference == "both_oracle" else []
                found = []
                if memory is not None:
                    crop = crops(t)
                    found = memory.guesses(shape, seen, sampled(crop, pixels_of(seen, view(t))), rng) if crop is not None else []
                    found = (found + [guess] * KEEP)[:KEEP]
                fits = fitted_many(shape, seen, [guess, chained, *turns, *looked, *found])
                features = fit_features(fits, shape, seen, (src_key, dst_key, poses[key]), (src_last, dst_last, poses[t - 1]), guess, view(t), colours)
                errors = np.array([fit_error(fit, motions[t], shape) for fit in fits])
                if log is not None:
                    log.append((t, features, errors))
                guess = fits[picked(reference, features, errors, picker)]
            else:
                guess = fitted_to_shape(shape, seen, motions[t] if reference == "true_start" else guess)
        poses[t] = guess
        own[t] = window([guess], t)
        shown = observed(own[t], t, clip)
        if len(shown) >= MIN_POINTS:
            seen_frames.append(t)
            if memory is not None and looks_right(looks([guess], shape, colours, shown, view(t)))[0]:
                remember(t)
            if reference != "anchor" and turned(poses[key], poses[t]) > REANCHOR_DEG:
                key = t
        step = poses[t] @ np.linalg.inv(poses[t - 1])
    return np.stack([poses.get(t, np.eye(4)) for t in range(T)])


def started_object(start, t, raw_labels, true_poses, clip):
    b = int(np.bincount(raw_labels[t][start]).argmax())
    if b == 0 or len(observed(start, t, clip)) < MIN_POINTS:
        return None
    return SimpleNamespace(start=start, anchor=t, body=b, fit=true_poses[b - 1, t], motions=true_poses[b - 1] @ np.linalg.inv(true_poses[b - 1, t]), log=[])


def tracked(reference, scene, find, raw_labels, surface, true_poses, colours, picker=None, looker=None, crops=None, refine=None):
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
            fitted = lambda starts, t, mask, o=o: refine(o.body, [s @ o.fit for s in starts], t, scene.clip, mask) @ np.linalg.inv(o.fit)
            o.run = body_poses(t, T, reference, o.shape, o.motions, scene, start, picker, o.log, colours[o.body - 1], looker, crops, fitted)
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


def fitted_clip(job):
    path, args = job
    torch.set_num_threads(1)
    clip, truth = load(path, args.inputs, "tracking")
    raw_labels = np.load(args.cache / f"{clip.name}.labels.npy")
    find = Find(args.finder, args.cache, clip.name)
    refine = Correct(args.cache / f"{clip.name}.meshes.npz", args.correct) if "refined" in (args.only or REFERENCES[args.inputs]) else None
    picker = load_picker(args.picker) if args.picker else None
    looker = load_looker(args.looker) if args.looker else None
    surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
    true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
    T = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, args.max_size)
    crops = FrameFeatures(args.cache / clip.name, W0)
    flows = SavedFlows(args.cache / f"{clip.name}.flows{args.max_size}all.npz")
    scene = SimpleNamespace(clip=clip, flows=flows, scale=W0 / W, cells=cell_points(clip, (OUT, OUT)))
    starts = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
    colours = np.load(args.cache / f"{clip.name}.surface_rgb.npy")
    moving = [b + 1 for b in range(len(true_poses)) if turned(true_poses[b, 0], true_poses[b, -1]) > 1 or np.linalg.norm(true_poses[b, -1, :3, 3] - true_poses[b, 0, :3, 3]) > 0.01]
    lines = []
    for r in args.only or REFERENCES[args.inputs]:
        objects, unmatched, repeated = tracked(r, scene, find, raw_labels, surface, true_poses, colours, picker, looker, crops, refine)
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
    p.add_argument("--picker", type=Path)
    p.add_argument("--looker", type=Path)
    p.add_argument("--finder", type=Path, required=True)
    p.add_argument("--correct", type=Path, help="the trained refiner; none: FoundationPose's released one")
    args = p.parse_args()
    for r in args.only or REFERENCES[args.inputs]:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, {args.inputs} depth and camera, each frame the finder (Pi4 features, raw flow from the last frame, the window of each tracked object under its constant-speed and keyframe-flow poses) gives each tracked object its mask (the cells correct fits to) and new masks start new objects (no true mask), each given the true mesh of the body it overlaps most at its true pose in that frame (the stand-in for stage 3, which makes the shape where it is first seen); points owned by the nearest object under its pose, else static; "
                            f"anchor: Kabsch on flow matches from frame 0; keyframe: the flow from the last keyframe after its pose, "
                            f"then ICP of the seen depth points to the mesh, a new keyframe once turned {REANCHOR_DEG} deg; multistart: also ICP from the t-1 flow fit "
                            f"and the 24 cube turns of the last pose, picked by depth gap + keyframe flow gap + free-space and off-mask shares (multistart), "
                            f"the picker net (learned) or the true pose (multistart_oracle); true_start: ICP from the true pose; true_seen: the true pose when "
                            f"{MIN_POINTS} depth points are seen, else constant speed; true_bridged: hidden stretches between seen frames joined (slerp); "
                            f"constant speed under {MIN_POINTS} matches; tracking mode")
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
