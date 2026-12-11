"""Step 2 with no network: each frame the coded physics plays every body on, then each seen body's
whole shape is fitted to its mask's depth points; the point tracks are read off the bodies."""

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull, cKDTree

from genpoint3d.harness.clips import in_camera
from genpoint3d.harness.score import transform
from genpoint3d.network.appearance import read
from genpoint3d.network.fit import LEAST_INLIERS, anchored_fit, fitted, pose, posed
from genpoint3d.network.physics import Matter, State, frame_on
from genpoint3d.train.data.mujoco_clip import SURFACE_POINTS
from genpoint3d.train.tools.kabsch import robust_kabsch, turn_vector

MIN_POINTS = 30
MOST_POINTS = 1500
SLEEP_SPEED, SLEEP_SPIN = 0.05, 0.5
LEAST_LIKENESS, LEAST_MATCHES, REFITS = 0.5, 12, 3
MEMORY_GAP, MEMORY_POINTS = 0.005, 300


def true_shape(mj, b, local):
    return mj.surface[b], mj.hull[b]


def seen_hull(mj, b, local):
    hull = ConvexHull(local, qhull_options="QJ")
    mesh = trimesh.Trimesh(local, hull.simplices)
    return np.asarray(trimesh.sample.sample_surface_even(mesh, SURFACE_POINTS, seed=0)[0]), local[np.unique(hull.simplices)]


SHAPES = {"true_shape": true_shape, "seen_hull": seen_hull}


def placed(shape, local):
    surface, hull = shape
    tree = cKDTree(surface)
    T, gap = fitted(tree, surface, local, np.eye(4))
    return posed(T, surface), posed(T, hull), gap


def matter_of(mj, drawn, hulls) -> Matter:
    hulls = [np.zeros((0, 3)) if h is None else h - mj.centre_of_mass[b] for h, b in zip(hulls, drawn)]
    most = max(1, max(len(h) for h in hulls))
    corners = np.zeros((len(drawn), most, 3))
    real = np.zeros((len(drawn), most), bool)
    for k, h in enumerate(hulls):
        corners[k, :len(h)], real[k, :len(h)] = h, True
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    return Matter(t(corners), torch.from_numpy(real), t(mj.mass[drawn]), t(mj.inertia[drawn]),
                  t(mj.friction[drawn] * mj.floor_friction), t(mj.bounce[drawn] * mj.floor_bounce), mj.floor_z, t(mj.gravity))


def seen_points(mask, depth, K, cam_to_world, rng):
    v, u = np.nonzero(binary_erosion(mask))
    if len(v) > MOST_POINTS:
        pick = rng.choice(len(v), MOST_POINTS, replace=False)
        v, u = v[pick], u[pick]
    cam = in_camera(np.stack([u + 0.5, v + 0.5], 1), depth[v, u].astype(np.float64), K)
    return cam @ cam_to_world[:3, :3].T + cam_to_world[:3, 3], np.stack([u, v], 1)


def matched_pose(memory, points, likeness):
    where, look = memory
    a, b = F.normalize(likeness, dim=-1), F.normalize(look, dim=-1)
    sim = a @ b.T
    best, back = sim.argmax(1), sim.argmax(0)
    mutual = (back[best] == torch.arange(len(a))) & (sim.max(1).values > LEAST_LIKENESS)
    if int(mutual.sum()) < LEAST_MATCHES:
        return None
    src, dst = torch.from_numpy(where)[best[mutual]], torch.from_numpy(points)[mutual.numpy()]
    R, ms, md, _ = robust_kabsch(torch.ones(len(src), dtype=torch.float64), src, dst, REFITS)
    R, ms, md = R.numpy(), ms.numpy(), md.numpy()
    return pose(R, md - R @ ms)


def origin_pose(turn, centre, com):
    return pose(turn, centre - turn @ com)


def turn_error_deg(R, true_R):
    relative = np.einsum("...ij,...kj->...ik", R, true_R)
    return np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def taken_in(fit, k, turn, centre, speed, spin, awake, com, rate):
    fit_centre = fit[:3, :3] @ com + fit[:3, 3]
    speed[k] = speed[k] + rate * (fit_centre - centre[k])
    spin[k] = spin[k] + rate * turn_vector(torch.from_numpy(fit[:3, :3] @ turn[k].T)).numpy()
    turn[k], centre[k] = fit[:3, :3], fit_centre
    awake[k] = float(np.linalg.norm(speed[k]) > SLEEP_SPEED or np.linalg.norm(spin[k]) > SLEEP_SPIN)


def placed_points(local, world, mine, t, query_t, at):
    new = mine[query_t[mine] == t]
    local[new] = (world[t, new] - at[:3, 3]) @ at[:3, :3]


def body_poses(clip, truth, mj, depth, shape_of, beta=1.0, appearance=None, true_turn_at_comebacks=False, point_tracks=None):
    drawn = mj.drawn
    B, T, given = len(drawn), clip.length, truth.given
    com = mj.centre_of_mass[drawn]
    surfaces, hulls, trees = [None] * B, [None] * B, [None] * B
    matter = matter_of(mj, drawn, hulls)
    cam_to_world = np.linalg.inv(truth.world_to_cam)
    rng = np.random.default_rng(0)
    state = State(torch.eye(3, dtype=torch.float64).repeat(B, 1, 1), torch.zeros(B, 3, dtype=torch.float64),
                  torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, dtype=torch.float64))
    poses = np.tile(np.eye(4), (T, B, 1, 1))
    first = np.full(B, -1)
    misfit, placing = [], []
    masks = [[mj.seg[t] == mj.segment[b] for b in drawn] for t in range(given)]
    if appearance is not None:
        seen = [(t, k) for t in range(given) for k in range(B) if binary_erosion(masks[t][k]).sum() >= MIN_POINTS]
        grids, boxes = appearance.grids(clip.frames, [(t, masks[t][k]) for t, k in seen])
        looks = {tk: (g, box) for tk, g, box in zip(seen, grids, boxes)}
    memory, found = [None] * B, 0
    last_seen, fitted_once, moving_at_first, comebacks = np.full(B, -1), np.zeros(B, bool), np.zeros(B, bool), []
    measured, gaps, inliers = np.zeros((T, B), bool), np.zeros((T, B)), np.zeros((T, B), int)
    if point_tracks is not None:
        world, tracked_seen, query_t, body_of = point_tracks
        local = np.full((len(query_t), 3), np.nan)
    for t in range(T):
        if t:
            state = frame_on(matter, state, mj.fps)
        turn, centre, speed, spin, awake = (x.numpy().copy() for x in (state.turn, state.centre, state.speed, state.spin, state.awake))
        for k, b in enumerate(drawn):
            if t >= given:
                break
            mask = masks[t][k]
            if binary_erosion(mask).sum() < MIN_POINTS:
                continue
            points, uv = seen_points(mask, depth[t], clip.intrinsics, cam_to_world[t], rng)
            likeness = read(*looks[t, k], uv) if appearance is not None else None
            if first[k] < 0:
                first[k] = t
                truth_pose = mj.pose[t, b]
                surfaces[k], hulls[k], gap = placed(shape_of(mj, b, (points - truth_pose[:3, 3]) @ truth_pose[:3, :3]),
                                                    (points - truth_pose[:3, 3]) @ truth_pose[:3, :3])
                trees[k] = cKDTree(surfaces[k])
                matter = matter_of(mj, drawn, hulls)
                placing.append(gap)
                turn[k], centre[k] = truth_pose[:3, :3], truth_pose[:3, :3] @ com[k] + truth_pose[:3, 3]
                speed[k], spin[k], awake[k] = 0, 0, 1
                last_seen[k] = t
                moving_at_first[k] = np.linalg.norm(mj.centre_speed[t, b]) > SLEEP_SPEED or np.linalg.norm(mj.spin[t, b]) > SLEEP_SPIN
                if appearance is not None:
                    memory[k] = ((points - truth_pose[:3, 3]) @ truth_pose[:3, :3], likeness)
                if point_tracks is not None:
                    placed_points(local, world, np.flatnonzero(body_of == k), t, query_t, truth_pose)
                continue
            if point_tracks is not None:
                mine = np.flatnonzero(body_of == k)
                use = mine[tracked_seen[t, mine] & ~np.isnan(local[mine, 0])]
                played = origin_pose(turn[k], centre[k], com[k])
                fit, inliers[t, k] = anchored_fit(local[use], world[t, use], played, rng)
                placed_points(local, world, mine, t, query_t, fit if inliers[t, k] >= LEAST_INLIERS else played)
                if inliers[t, k] < LEAST_INLIERS:
                    continue
                measured[t, k] = True
                taken_in(fit, k, turn, centre, speed, spin, awake, com[k], beta * mj.fps)
                continue
            comeback = last_seen[k] < t - 1 or (not fitted_once[k] and moving_at_first[k])
            last_seen[k], fitted_once[k] = t, True
            start, looked = origin_pose(turn[k], centre[k], com[k]), None
            if appearance is not None:
                looked = matched_pose(memory[k], points, likeness)
                if looked is not None:
                    start, found = looked, found + 1
            if comeback and true_turn_at_comebacks:
                start = origin_pose(mj.pose[t, b, :3, :3], centre[k], com[k])
            fit, gap = fitted(trees[k], surfaces[k], points, start)
            if comeback:
                comebacks.append(dict(t=t, k=k, matched=looked is not None, start_deg=float(turn_error_deg(start[:3, :3], mj.pose[t, b, :3, :3])),
                                      fit_deg=float(turn_error_deg(fit[:3, :3], mj.pose[t, b, :3, :3]))))
            misfit.append(gap)
            measured[t, k], gaps[t, k] = True, gap
            if appearance is not None and gap < MEMORY_GAP:
                keep = rng.choice(len(points), min(MEMORY_POINTS, len(points)), replace=False)
                memory[k] = (np.concatenate([memory[k][0], (points[keep] - fit[:3, 3]) @ fit[:3, :3]]), torch.cat([memory[k][1], likeness[keep]]))
            taken_in(fit, k, turn, centre, speed, spin, awake, com[k], beta * mj.fps)
        state = State(*(torch.from_numpy(x) for x in (turn, centre, speed, spin, awake)))
        for k in range(B):
            poses[t, k] = origin_pose(turn[k], centre[k], com[k])
    for k in range(B):
        if first[k] > 0:
            poses[:first[k], k] = poses[first[k], k]
    return poses, first, dict(misfit=misfit, placing=placing, found=found, measured=measured, gaps=gaps, comebacks=comebacks, inliers=inliers)


def tracks(clip, truth, mj, poses):
    drawn = list(mj.drawn)
    world = transform(clip.query_xyz, np.linalg.inv(truth.world_to_cam[0]))
    px = np.floor(clip.query_xy).astype(int)
    label = mj.seg[clip.query_t, px[:, 1], px[:, 0]]
    out = np.repeat(world[None], clip.length, 0)
    for k, b in enumerate(drawn):
        rows = np.flatnonzero(label == mj.segment[b])
        if not len(rows):
            continue
        at = poses[clip.query_t[rows], k]
        local = np.einsum("nji,nj->ni", at[:, :3, :3], world[rows] - at[:, :3, 3])
        out[:, rows] = np.einsum("tij,nj->tni", poses[:, k, :3, :3], local) + poses[:, None, k, :3, 3]
    return transform(out, truth.world_to_cam[0])
