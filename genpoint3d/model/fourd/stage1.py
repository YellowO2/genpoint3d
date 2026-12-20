# stage 1 and its ceilings: each frame, find gives each tracked object its mask (from where it should be and how it looked when last found) and starts new ones, each traced back to frame 0 the moment it starts; correct (refined) fixes each body's pose, constant speed when too few points
import argparse
import json
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch
import trimesh

from genpoint3d.data.clips import in_camera, keep_settings, load, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.model.fourd.finder import OUT, OVERLAP, Find, saved_flow
from genpoint3d.model.fourd.data import COLOURED, SavedFlows, padded, pi4_size
from genpoint3d.model.fourd.correct import Correct
from genpoint3d.model.fourd.predict import MEMORY, POINTS, WIDTH, Predict
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
TRUE_FIND = ("refined_true_find", "refined_true_start", "refined_true_coast")
REFERENCES = {"true": ("true_seen", "true_bridged", "refined"), "estimated": ("refined",)}
REANCHOR_DEG = 30
KUBRIC_UP = np.array([0.0, 0.0, 1.0])
NEAR = 0.08
HYPOTHESES = 128
INLIER = 0.05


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


def matches(on_a, a, t, flows, clip, scale):
    flow, seen = flows[(min(a, t), max(a, t))]
    H, W = flow.shape[:2]
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE].reshape(2, -1)
    src = np.stack([u, v], 1) * scale
    dst = (flow[v, u] + 0.5) * scale - 0.5
    inside = (dst >= 0).all(1) & (dst < np.array(clip.frames.shape[1:3][::-1]) - 1).all(1)
    dst = np.where(inside[:, None], dst, 0)
    at_a, at_t = (src, dst) if a < t else (dst, src)
    cell = lambda xy: (xy * np.array(on_a.shape[::-1]) / np.array(clip.frames.shape[1:3][::-1])).astype(int)
    keep = on_a[tuple(cell(at_a).T[::-1])] & inside & (seen[v, u] >= VISIBLE)
    a_world, a_ok = lift(at_a[keep], a, clip)
    t_world, t_ok = lift(at_t[keep], t, clip)
    ok = a_ok & t_ok
    return a_world[ok], t_world[ok]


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


class Ask(tuple):
    pass


def planes(clip, count=6, near=0.01, smallest=0.03):
    points = []
    for t in (0, len(clip.depth) // 2, len(clip.depth) - 1):
        H, W = clip.depth.shape[1:3]
        v, u = np.nonzero(np.isfinite(clip.depth[t]) & (clip.depth[t] > 0))
        cam = in_camera(np.stack([u + 0.5, v + 0.5], 1), clip.depth[t][v, u], clip.intrinsics)
        points.append(transform(cam, np.linalg.inv(clip.world_to_cam[t])))
    left = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points))).voxel_down_sample(near)
    total, found = len(left.points), []
    for _ in range(count):
        if len(left.points) < smallest * total:
            break
        plane, inliers = left.segment_plane(near, 3, 1000)
        if len(inliers) < smallest * total:
            break
        found.append((np.asarray(plane[:3]), plane[3], len(inliers)))
        left = left.select_by_index(inliers, invert=True)
    return found


def ground(clip):
    camera = np.linalg.inv(clip.world_to_cam[0])[:3, 3]
    found = planes(clip)
    n, d, _ = max(found, key=lambda plane: plane[2])
    up = n if n @ camera + d > 0 else -n
    floor = -d if n @ camera + d > 0 else d
    walls = [(m, e) for m, e, _ in found if abs(m @ up) < np.sin(np.radians(20))]
    return up, floor, walls


def upright(up, floor):
    axis = np.cross(up, KUBRIC_UP)
    turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.arccos(np.clip(up @ KUBRIC_UP, -1, 1))).as_matrix() if np.linalg.norm(axis) > 1e-9 else np.eye(3)
    frame = np.eye(4)
    frame[:3, :3] = turn
    frame[2, 3] = -floor
    return frame


def learned_predict(weights, surface, frame):
    model = Predict().cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cuda"))
    points = torch.from_numpy(surface[:, np.random.default_rng(0).choice(surface.shape[1], POINTS, replace=False)]).float().cuda()

    def predicted(asking):
        before = torch.from_numpy(np.stack([frame @ a @ o.fit for a, _, _, o in asking])).float().cuda()[None]
        now = torch.from_numpy(np.stack([frame @ b @ o.fit for _, b, _, o in asking])).float().cuda()[None]
        shapes = points[[o.body - 1 for *_, o in asking]][None]
        present = torch.ones(1, len(asking), dtype=torch.bool, device="cuda")
        blank = (torch.zeros(MEMORY, device="cuda"), torch.zeros(8, 3, device="cuda"), torch.zeros(WIDTH, device="cuda"))
        memory, target, mixed = (torch.stack(x)[None] for x in zip(*[getattr(o, "recalled", blank) for *_, o in asking]))
        seen = torch.tensor([[seen and hasattr(o, "recalled") for _, _, seen, o in asking]], device="cuda")
        with torch.no_grad():
            memory = model.remembered(memory, mixed, target, now, shapes, seen)
            pose, target, mixed = model(before, now, shapes, present, memory)
        for i, (*_, o) in enumerate(asking):
            o.recalled = (memory[0, i], target[0, i], mixed[0, i])
        return [np.linalg.inv(frame) @ p @ np.linalg.inv(o.fit) for p, (*_, o) in zip(pose[0].double().cpu().numpy(), asking)]
    return predicted


def body_poses(anchor, T, reference, shape, motions, scene, start, refine, look_back):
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
    pair = lambda a, t: matches(own[a], a, t, scene.flows, clip, scene.scale)
    poses = {anchor: np.eye(4)}
    rng = np.random.default_rng(0)

    def walked(frames, step, mask_at=None, forward=False):
        key, before, seen = anchor, anchor, True
        for t in frames:
            coasting = motions[t] if reference == "refined_true_start" else step @ poses[before]
            if forward and scene.predict and reference != "refined_true_start":
                coasting = yield Ask((np.linalg.inv(step) @ poses[before], poses[before], seen))
            src, dst = pair(key, t)
            keyed = ransac(transform(src, np.linalg.inv(poses[key])), dst, INLIER * radius, rng)[0] if len(src) >= MIN_POINTS else coasting
            expected = window([coasting, keyed], t)
            own[t] = mask_at(t, expected) if mask_at else (yield expected)
            seen = len(observed(own[t], t, clip)) >= MIN_POINTS
            poses[t] = refine([poses[before], coasting], t, own[t]) if seen else motions[t] if reference == "refined_true_coast" else coasting
            own[t] = window([poses[t]], t)
            if len(observed(own[t], t, clip)) >= MIN_POINTS and turned(poses[key], poses[t]) > REANCHOR_DEG:
                key = t
            step = poses[t] @ np.linalg.inv(poses[before])
            before = t

    next(walked(range(anchor - 1, -1, -1), np.eye(4), look_back), None)
    yield from walked(range(anchor + 1, T), poses[anchor] @ np.linalg.inv(poses[anchor - 1]) if anchor > 0 else np.eye(4), forward=True)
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
        masks, new = find(t, expected, [o.memory for o in shown])
        for o in waiting:
            o.found = np.zeros_like(o.expected)
        for o, mask in zip(shown, masks):
            o.found = mask
        if reference in TRUE_FIND:
            for o in waiting:
                o.found = raw_labels[t] == o.body
        if reference in TRUE_FIND:
            new = [raw_labels[t] == b for b in np.unique(raw_labels[t]) if b > 0 and b not in {o.body for o in objects}]
        for o in waiting:
            if len(observed(o.found, t, scene.clip)) >= MIN_POINTS:
                o.memory = find.look_of(t, o.found)
            o.seen += o.found.sum()
            advance(o, o.found)
        for start in new:
            if any((start & o.found).sum() > start.sum() / 2 for o in waiting):
                repeated += 1
                continue
            o = started_object(start, t, raw_labels, true_poses, scene.clip)
            if o is None:
                unmatched += 1
                continue
            o.shape = transform(surface[o.body - 1], o.fit)
            fitted = lambda starts, f, mask, o=o: refine(o.body, [s @ o.fit for s in starts], f, scene.clip, mask, abs(f - o.anchor) + 1) @ np.linalg.inv(o.fit)
            looked_back = (lambda f, expected, o=o: raw_labels[f] == o.body) if reference in TRUE_FIND else (lambda f, expected, o=o: find(f, [expected], [o.memory])[0][0])
            o.run = body_poses(t, T, reference, o.shape, o.motions, scene, start, fitted, looked_back)
            o.seen = start.sum()
            o.memory = find.look_of(t, start)
            objects.append(o)
            advance(o, None)
        asking = [o for o in objects if isinstance(o.expected, Ask)]
        if asking:
            for o, pose in zip(asking, scene.predict([(*o.expected, o) for o in asking])):
                advance(o, pose)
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
    refine = Correct(args.cache / f"{clip.name}.meshes.npz", args.correct, args.shapes / clip.name if args.shapes_by_clip else args.shapes) if {"refined", *TRUE_FIND} & set(args.only or REFERENCES[args.inputs]) else None
    surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
    if args.shapes_by_clip:
        surface = shape_points(newest(args.shapes / clip.name), args.cache / f"{clip.name}.meshes.npz", surface.shape[1])
    true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
    T = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, args.max_size)
    flows = SavedFlows(args.cache / f"{clip.name}.flows{args.max_size}all.npz")
    up, floor, walls = ground(clip)
    scene = SimpleNamespace(clip=clip, flows=flows, walls=walls, scale=W0 / W, cells=cell_points(clip, (OUT, OUT)),
                            predict=learned_predict(args.predictor, surface, upright(up, floor)) if args.predict == "learned" else None)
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
    p.add_argument("--predict", choices=("learned", "constant"), default="learned", help="the predicted pose: predict.py's network with every object at once, in a frame with z up and the floor at 0 (the up and floor from the largest plane in the depth), or constant speed")
    p.add_argument("--predictor", type=Path, help="predict.py's weights, needed for --predict learned")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--finder", type=Path, required=True)
    p.add_argument("--correct", type=Path, help="the trained refiner; none: FoundationPose's released one")
    p.add_argument("--shapes", type=Path, default=COLOURED, help="each asset's mesh with colours: the true ones, or decoded from its cube (decode.py)")
    p.add_argument("--shapes-by-clip", action="store_true", help="--shapes holds a folder for each clip, as build.py's shapes made from the frames; they also give the points each object owns. A clip folder may hold one folder per number of frames seen (1, 2, 4, ...): correct then draws the shape built from as many frames as the object has been seen in")
    args = p.parse_args()
    assert args.predict == "constant" or args.predictor, "--predict learned needs --predictor"
    for r in args.only or REFERENCES[args.inputs]:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, {args.inputs} depth and camera; each frame the finder (Pi4 features, raw flow from the last frame, the window of each tracked object under its constant-speed and keyframe-flow poses) gives each tracked object its mask, and new masks start new objects; two objects whose windows overlap over half are one; each new object gets the true mesh of the body it overlaps most at its true pose in that frame (the stand-in for stage 3); "
                            f"refined: an object started after frame 0 is first traced back to frame 0 (find's mask of its window and correct each frame, time running backwards); correct (correct.py) from the last pose, constant speed and the last turn at the mask's centre, the scorer keeps the best, the predicted pose (predict.py's network, or constant speed) kept under {MIN_POINTS} seen points; refined_true_find: the same, each body started from its true mask the first frame it shows and given its true mask every frame (find's ceiling); refined_true_start: the same, and the predicted pose each frame is the true one (predict's ceiling); refined_true_coast: the true pose only while under {MIN_POINTS} points are seen (predict's ceiling for hidden bodies alone); "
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
