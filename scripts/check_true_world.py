import argparse
import json
import os
import tempfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as pb
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from genpoint3d.tools.kubric_models import fetch, shape
from genpoint3d.harness.score import metres_per_px, spread
from genpoint3d.train.tools.metrics import MOVING_PX, tapvid3d_metrics

GSO = "https://storage.googleapis.com/kubric-public/assets/GSO/GSO.json"
FPS, SUBSTEPS, FRAMES, SETTLE = 30, 8, 60, 60
SIZE, FOV, NEAR, FAR = 256, 60.0, 0.05, 10.0
FOCAL = SIZE / 2 / np.tan(np.radians(FOV / 2))
POINTS, DENSE = 64, 1500
PIECES, PIECE_DEPTH = 16, 0.003
LONGEST = (0.05, 0.4)
FRICTION, BOUNCE, DENSITY = (0.2, 1.0), (0.0, 0.8), (100.0, 1500.0)
DEPTH_SHARED, DEPTH_JITTER, TURN_SHARED, TURN_JITTER = 0.02, 0.005, 3.0, 1.0
HORIZONS = {"1-5": (1, 5), "6-15": (6, 15), "16+": (16, FRAMES)}
DOSES = {"nudge": (1e-4, 0.01, 1e-4, 1e-3), "small": (0.002, 1.0, 0.02, 0.3), "tracker": (0.005, 3.0, 0.1, 1.0)}
WORLDS = 16
REAPPEAR = 15
ENSEMBLE = ("true", "one_world", "many_worlds_median", "many_worlds_medoid", "best_of_many", "baseline_still", "baseline_constant_speed")
RUNGS = ("true", "true_nudged_0.1mm", "speed_from_3_frames", "shape_from_seen_side", "shape_whole_convex", "shape_seen_pieces", "shape_whole_pieces", "shape_true_rebuilt", "shape_true_moved_1mm", "average_grip", "average_bounce",
         "average_density", "depth_model_pose_error", "all_estimated", "baseline_still", "baseline_constant_speed")


def mean_of(span):
    return (span[0] + span[1]) / 2


def matrix(pos, orn):
    out = np.eye(4)
    out[:3, :3] = np.array(pb.getMatrixFromQuaternion(orn)).reshape(3, 3)
    out[:3, 3] = pos
    return out


def quaternion(rot):
    return Rotation.from_matrix(rot).as_quat().tolist()


def fresh_world():
    pb.resetSimulation()
    pb.setGravity(0, 0, -9.81)
    pb.setTimeStep(1 / (FPS * SUBSTEPS))
    pb.setPhysicsEngineParameter(deterministicOverlappingPairs=1)
    floor = pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_PLANE))
    return floor


def set_material(body, friction, bounce):
    pb.changeDynamics(body, -1, lateralFriction=friction, restitution=bounce)


def convex_pieces(points, seed):
    centre = points.mean(0)
    label = kmeans2(points, min(PIECES, len(points) // 8), seed=seed, minit="++")[1]
    lines, base = [], 1
    for k in np.unique(label):
        patch = points[label == k]
        inward = centre - patch
        patch = np.concatenate([patch, patch + PIECE_DEPTH * inward / np.linalg.norm(inward, axis=1, keepdims=True).clip(1e-9)])
        if len(patch) < 8 or np.linalg.matrix_rank(patch - patch.mean(0), tol=1e-5) < 3:
            continue
        walls = ConvexHull(patch).simplices
        lines += [f"o piece{k}"] + [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in patch] + [f"f {a + base} {b + base} {c + base}" for a, b, c in walls]
        base += len(patch)
    file = tempfile.NamedTemporaryFile("w", suffix=".obj", delete=False)
    file.write("\n".join(lines) + "\n")
    file.close()
    return file.name


def moved_copy(model_dir, sigma, rng):
    lines = (model_dir / "collision_geometry.obj").read_text().splitlines()
    out = []
    for line in lines:
        part = line.split()
        if part[:1] == ["v"]:
            x = np.array([float(v) for v in part[1:4]]) + rng.normal(0, sigma, 3)
            line = f"v {x[0]:.7f} {x[1]:.7f} {x[2]:.7f}"
        out.append(line)
    file = tempfile.NamedTemporaryFile("w", suffix=".obj", delete=False)
    file.write("\n".join(out) + "\n")
    file.close()
    return file.name


def add_object(model_dir, mass, friction, bounce, hull=None, keep_inertia=False, drawn=False, pieces=None):
    if pieces is not None:
        collision = pb.createCollisionShape(pb.GEOM_MESH, fileName=pieces)
        os.unlink(pieces)
        whole = pb.loadURDF(str(model_dir / "object.urdf"), flags=pb.URDF_IGNORE_VISUAL_SHAPES)
        info = pb.getDynamicsInfo(whole, -1)
        pb.removeBody(whole)
        body = pb.createMultiBody(mass, collision, baseInertialFramePosition=list(info[3]), baseInertialFrameOrientation=list(info[4]))
        pb.changeDynamics(body, -1, localInertiaDiagonal=(np.array(info[2]) * mass / info[0]).tolist())
    elif hull is None:
        body = pb.loadURDF(str(model_dir / "object.urdf"), flags=0 if drawn else pb.URDF_IGNORE_VISUAL_SHAPES)
        info = pb.getDynamicsInfo(body, -1)
        pb.changeDynamics(body, -1, mass=mass, localInertiaDiagonal=(np.array(info[2]) * mass / info[0]).tolist())
    else:
        centre = hull.mean(0)
        if len(hull) >= 8 and np.linalg.matrix_rank(hull - centre, tol=1e-4) == 3:
            collision = pb.createCollisionShape(pb.GEOM_MESH, vertices=hull.tolist())
        else:
            collision = pb.createCollisionShape(pb.GEOM_SPHERE, radius=max(0.01, float(np.ptp(hull, 0).max()) / 2) if len(hull) else 0.01)
        if keep_inertia:
            whole = pb.loadURDF(str(model_dir / "object.urdf"), flags=pb.URDF_IGNORE_VISUAL_SHAPES)
            info = pb.getDynamicsInfo(whole, -1)
            pb.removeBody(whole)
            body = pb.createMultiBody(mass, collision, baseInertialFramePosition=list(info[3]), baseInertialFrameOrientation=list(info[4]))
            pb.changeDynamics(body, -1, localInertiaDiagonal=(np.array(info[2]) * mass / info[0]).tolist())
        else:
            body = pb.createMultiBody(mass, collision, baseInertialFramePosition=centre.tolist())
    set_material(body, friction, bounce)
    return body


def link_to_com(body):
    info = pb.getDynamicsInfo(body, -1)
    return matrix(info[3], info[4])


def link_pose(body):
    pos, orn = pb.getBasePositionAndOrientation(body)
    return matrix(pos, orn) @ np.linalg.inv(link_to_com(body))


def set_state(body, pose, speed, spin, speed_at=None):
    com = pose @ link_to_com(body)
    pb.resetBasePositionAndOrientation(body, com[:3, 3].tolist(), quaternion(com[:3, :3]))
    shift = np.zeros(3) if speed_at is None else com[:3, 3] - speed_at
    pb.resetBaseVelocity(body, (speed + np.cross(spin, shift)).tolist(), spin.tolist())


def step_frame():
    for _ in range(SUBSTEPS):
        pb.stepSimulation()


def overlaps(body, others):
    pb.performCollisionDetection()
    return any(pb.getContactPoints(body, o) for o in others)


def place(body, others, rng, spot):
    for _ in range(100):
        pos, orn = spot(rng)
        pb.resetBasePositionAndOrientation(body, pos, orn)
        if not overlaps(body, others):
            return
    raise RuntimeError("no free place for an object")


def camera(rng):
    az, dist, height = rng.uniform(0, 2 * np.pi), rng.uniform(1.2, 2.0), rng.uniform(0.7, 1.4)
    eye = np.array([dist * np.cos(az), dist * np.sin(az), height])
    target = np.array([0.0, 0.0, 0.1])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return eye, target, np.stack([right, down, forward])


def to_cam(world, eye, rot):
    return (world - eye) @ rot.T


def pixels(cam):
    z = np.clip(cam[..., 2], 1e-6, None)
    return np.stack([FOCAL * cam[..., 0] / z + SIZE / 2, FOCAL * cam[..., 1] / z + SIZE / 2], -1)


def render(eye, target):
    view = pb.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1])
    proj = pb.computeProjectionMatrixFOV(FOV, 1.0, NEAR, FAR)
    _, _, _, depth, seg = pb.getCameraImage(SIZE, SIZE, view, proj, renderer=pb.ER_TINY_RENDERER)
    depth = np.asarray(depth, dtype=np.float64).reshape(SIZE, SIZE)
    return FAR * NEAR / (FAR - (FAR - NEAR) * depth), np.asarray(seg).reshape(SIZE, SIZE)


def seen_now(cam, body, depth, seg):
    uv = np.floor(pixels(cam)).astype(int)
    inside = (cam[:, 2] > NEAR) & (uv >= 0).all(1) & (uv < SIZE).all(1)
    u, v = uv[:, 0].clip(0, SIZE - 1), uv[:, 1].clip(0, SIZE - 1)
    return inside & (seg[v, u] == body) & (np.abs(cam[:, 2] - depth[v, u]) < 0.005 + 0.005 * cam[:, 2])


def surface(name, home, longest, count, rng):
    corners, walls = shape(name, home, longest, file="visual_geometry.obj")
    tri = corners[np.array(walls)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    a, b = rng.random((2, count, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])


def make_scene(seed, models, home, cutoffs):
    rng = np.random.default_rng(seed)
    floor = fresh_world()
    floor_material = (rng.uniform(*FRICTION), rng.uniform(*BOUNCE))
    set_material(floor, *floor_material)
    things = []
    for kind, (name, longest, volume) in models:
        mass, friction, bounce = rng.uniform(*DENSITY) * volume, rng.uniform(*FRICTION), rng.uniform(*BOUNCE)
        things.append(dict(name=name, kind=kind, longest=longest, volume=volume, mass=mass, friction=friction, bounce=bounce))
    for kind in ("still", "thrown"):
        for t in things:
            if t["kind"] == kind:
                t["body"] = add_object(fetch(t["name"], home), t["mass"], t["friction"], t["bounce"], drawn=True)
                others = [o["body"] for o in things if "body" in o and o is not t]
                if kind == "still":
                    spot = lambda r: ([*r.uniform(-0.6, 0.6, 2), t["longest"] / 2 + 0.01], Rotation.random(random_state=r.integers(1 << 31)).as_quat().tolist())
                else:
                    spot = lambda r: ([*r.uniform(-0.4, 0.4, 2), r.uniform(0.3, 0.8)], Rotation.random(random_state=r.integers(1 << 31)).as_quat().tolist())
                place(t["body"], others, rng, spot)
        if kind == "still":
            for _ in range(SETTLE):
                step_frame()
            for t in things:
                if t["kind"] == "still":
                    pb.resetBaseVelocity(t["body"], [0, 0, 0], [0, 0, 0])
    for t in things:
        if t["kind"] == "thrown":
            pos = np.array(pb.getBasePositionAndOrientation(t["body"])[0])
            speed = np.array([*(rng.uniform(-1, 1, 2) - 1.2 * pos[:2]), rng.uniform(0, 1)])
            axis = rng.normal(size=3)
            pb.resetBaseVelocity(t["body"], speed.tolist(), (axis / np.linalg.norm(axis) * rng.uniform(0, 15)).tolist())
    eye, target, rot = camera(rng)
    for t in things:
        t["points"] = surface(t["name"], home, t["longest"], POINTS, rng)
        t["dense"] = surface(t["name"], home, t["longest"], DENSE, rng)
        t["seen"] = {k: np.zeros(DENSE, bool) for k in cutoffs}
    poses = np.zeros((FRAMES, len(things), 4, 4))
    com = np.zeros((FRAMES, len(things), 3))
    speed = np.zeros((FRAMES, len(things), 3))
    spin = np.zeros((FRAMES, len(things), 3))
    for f in range(FRAMES):
        if f <= max(cutoffs):
            depth, seg = render(eye, target)
        for i, t in enumerate(things):
            poses[f, i] = link_pose(t["body"])
            com[f, i] = pb.getBasePositionAndOrientation(t["body"])[0]
            v, w = pb.getBaseVelocity(t["body"])
            speed[f, i], spin[f, i] = v, w
            if f <= max(cutoffs):
                now = seen_now(to_cam(t["dense"] @ poses[f, i, :3, :3].T + poses[f, i, :3, 3], eye, rot), t["body"], depth, seg)
                for k in cutoffs:
                    if f <= k:
                        t["seen"][k] |= now
        step_frame()
    return dict(things=things, floor=floor_material, poses=poses, com=com, speed=speed, spin=spin, eye=eye, rot=rot)


def points_world(scene, poses):
    return np.concatenate([scene["things"][i]["points"] @ poses[:, i, :3, :3].transpose(0, 2, 1) + poses[:, i, None, :3, 3]
                           for i in range(len(scene["things"]))], 1)


def noisy(pose, eye, shared, rng):
    ray = pose[:3, 3] - eye
    dist = np.linalg.norm(ray)
    out = pose.copy()
    out[:3, 3] += ray / dist * (shared[0] + rng.normal(0, DEPTH_JITTER * dist))
    turn = Rotation.from_rotvec(shared[1] + np.radians(rng.normal(0, TURN_JITTER, 3))).as_matrix()
    out[:3, :3] = turn @ pose[:3, :3]
    return out


def estimated_speed(p2, p1, p0):
    speed = (3 * p0[:3, 3] - 4 * p1[:3, 3] + p2[:3, 3]) / 2 * FPS
    late = Rotation.from_matrix(p0[:3, :3] @ p1[:3, :3].T).as_rotvec()
    early = Rotation.from_matrix(p1[:3, :3] @ p2[:3, :3].T).as_rotvec()
    return speed, (1.5 * late - 0.5 * early) * FPS


def replay(scene, k, rung, home, rng, state=None):
    est_speed = rung in ("speed_from_3_frames", "all_estimated")
    est_shape = rung in ("shape_from_seen_side", "all_estimated")
    avg_grip = rung in ("average_grip", "all_estimated")
    avg_bounce = rung in ("average_bounce", "all_estimated")
    avg_density = rung in ("average_density", "all_estimated")
    pose_error = rung in ("depth_model_pose_error", "all_estimated")
    floor = fresh_world()
    set_material(floor, mean_of(FRICTION) if avg_grip else scene["floor"][0], mean_of(BOUNCE) if avg_bounce else scene["floor"][1])
    out = np.zeros((FRAMES - k - 1, len(scene["things"]), 4, 4))
    bodies = []
    for i, t in enumerate(scene["things"]):
        mass = mean_of(DENSITY) * t["volume"] if avg_density else t["mass"]
        friction = mean_of(FRICTION) if avg_grip else t["friction"]
        bounce = mean_of(BOUNCE) if avg_bounce else t["bounce"]
        hull = t["dense"][t["seen"][k]] if est_shape else t["dense"] if rung == "shape_whole_convex" else None
        cloud = t["dense"][t["seen"][k]] if rung == "shape_seen_pieces" else t["dense"] if rung == "shape_whole_pieces" else None
        pieces = convex_pieces(cloud, int(rng.integers(1 << 31))) if cloud is not None and len(cloud) >= 16 else None
        if rung in ("shape_true_rebuilt", "shape_true_moved_1mm"):
            pieces = moved_copy(fetch(t["name"], home), 0.0 if rung == "shape_true_rebuilt" else 0.001, rng)
        if cloud is not None and pieces is None:
            hull = cloud
        body = add_object(fetch(t["name"], home), mass, friction, bounce, hull, keep_inertia=rung != "all_estimated", pieces=pieces)
        recent = scene["poses"][k - 2:k + 1, i].copy()
        if rung == "true_nudged_0.1mm":
            recent[-1, :3, 3] += rng.normal(0, 1e-4, 3)
        if pose_error:
            dist = np.linalg.norm(recent[-1, :3, 3] - scene["eye"])
            shared = (rng.normal(0, DEPTH_SHARED * dist), np.radians(rng.normal(0, TURN_SHARED, 3)))
            recent = np.stack([noisy(p, scene["eye"], shared, rng) for p in recent])
        if state is not None:
            set_state(body, *state[i])
        elif est_speed:
            speed, spin = estimated_speed(*recent)
            set_state(body, recent[-1], speed, spin, recent[-1, :3, 3])
        else:
            set_state(body, recent[-1], scene["speed"][k, i], scene["spin"][k, i], None if pose_error else scene["com"][k, i])
        bodies.append(body)
    for f in range(FRAMES - k - 1):
        step_frame()
        out[f] = np.stack([link_pose(b) for b in bodies])
    return out


def perturbed(state, dose, rng):
    pos, turn, speed, spin = dose
    out = []
    for pose, v, w in state:
        moved = pose.copy()
        moved[:3, 3] += rng.normal(0, pos, 3)
        moved[:3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, turn, 3))).as_matrix() @ pose[:3, :3]
        out.append((moved, v + rng.normal(0, speed, 3), w + rng.normal(0, spin, 3)))
    return out


def medoid(worlds):
    apart = np.linalg.norm(worlds[:, None] - worlds[None], axis=-1).sum(1)
    pick = apart.argmin(0)
    return np.take_along_axis(worlds, pick[None, ..., None], 0)[0]


def best_of(worlds, truth):
    pick = np.linalg.norm(worlds - truth[None], axis=-1).argmin(0)
    return np.take_along_axis(worlds, pick[None, ..., None], 0)[0]


def blended(poses, observed):
    out = poses.copy()
    for i in range(poses.shape[1]):
        shift = observed[i, :3, 3] - poses[REAPPEAR, i, :3, 3]
        turn = Rotation.from_matrix(observed[i, :3, :3] @ poses[REAPPEAR, i, :3, :3].T).as_rotvec()
        for j in range(1, REAPPEAR):
            out[j, i, :3, :3] = Rotation.from_rotvec(turn * j / REAPPEAR).as_matrix() @ poses[j, i, :3, :3]
            out[j, i, :3, 3] = poses[j, i, :3, 3] + shift * j / REAPPEAR
    return out


def picked(scene, worlds, observed):
    out = worlds[0].copy()
    for i, t in enumerate(scene["things"]):
        local = t["points"]
        seen = local @ observed[i, :3, :3].T + observed[i, :3, 3]
        guess = np.einsum("wij,nj->wni", worlds[:, REAPPEAR, i, :3, :3], local) + worlds[:, REAPPEAR, i, None, :3, 3]
        out[:, i] = worlds[np.linalg.norm(guess - seen[None], axis=-1).mean(1).argmin(), :, i]
    return out


def ensemble_scores(scene, k, home, truth, truth_all, rng):
    exact = [(scene["poses"][k, i], scene["speed"][k, i], scene["spin"][k, i]) for i in range(len(scene["things"]))]
    start = scene["poses"][k][None]
    poses_of = lambda state: np.concatenate([start, replay(scene, k, "true", home, rng, state)])
    play = lambda state: points_world(scene, poses_of(state))
    out = {"true": scores(play(exact), truth, scene, k)}
    span = lambda poses: points_world(scene, poses)[:REAPPEAR]
    step = truth_all[k] - truth_all[k - 1]
    out["baseline_still"] = scores(np.repeat(truth[:1], len(truth), 0), truth, scene, k)
    out["baseline_constant_speed"] = scores(truth[:1] + np.arange(len(truth))[:, None, None] * step[None], truth, scene, k)
    for name, dose in DOSES.items():
        guess = perturbed(exact, dose, rng)
        one = poses_of(guess)
        world_poses = np.stack([poses_of(perturbed(guess, dose, rng)) for _ in range(WORLDS)])
        worlds = np.stack([points_world(scene, w) for w in world_poses])
        out[f"{name}/one_world"] = scores(points_world(scene, one), truth, scene, k)
        observed = np.stack([pose for pose, _, _ in perturbed([(p, np.zeros(3), np.zeros(3)) for p in scene["poses"][k + REAPPEAR]], dose, rng)])
        hidden = truth[:REAPPEAR]
        out[f"{name}/seen_again/one_world"] = scores(span(one), hidden, scene, k)
        out[f"{name}/seen_again/one_world_blended"] = scores(span(blended(one, observed)), hidden, scene, k)
        out[f"{name}/seen_again/many_worlds_picked"] = scores(span(picked(scene, world_poses, observed)), hidden, scene, k)
        out[f"{name}/seen_again/many_worlds_picked_blended"] = scores(span(blended(picked(scene, world_poses, observed), observed)), hidden, scene, k)
        out[f"{name}/seen_again/best_of_many"] = scores(best_of(worlds[:, :REAPPEAR], hidden), hidden, scene, k)
        out[f"{name}/many_worlds_median"] = scores(np.median(worlds, 0), truth, scene, k)
        out[f"{name}/many_worlds_medoid"] = scores(medoid(worlds), truth, scene, k)
        out[f"{name}/best_of_many"] = scores(best_of(worlds, truth), truth, scene, k)
    return out


def scores(pred, truth, scene, k):
    cam = lambda x: torch.from_numpy(to_cam(x, scene["eye"], scene["rot"])).float()[None]
    gt, pr = cam(truth), cam(pred)
    K = torch.tensor([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]]).float().expand(1, len(truth), 3, 3)
    start = gt[:, :1]
    moved = ((gt - start).norm(dim=-1) / metres_per_px(gt[..., 2], K)).amax(1)
    owner = np.repeat(np.arange(len(scene["things"])), POINTS)
    moving = torch.tensor([bool(moved[0, owner == i].max() > MOVING_PX) for i in owner])
    out = {}
    for name, (lo, hi) in HORIZONS.items():
        frames = torch.zeros(len(truth), dtype=torch.bool)
        frames[lo:hi + 1] = True
        frames[0] = False
        mask = (frames[:, None] & moving[None])[None]
        if mask.any():
            out[name] = tapvid3d_metrics(pr, gt, mask, K, scaling="none", per_clip=True)["average_pts_within_thresh"].item()
    frames = torch.ones(len(truth), dtype=torch.bool)
    frames[0] = False
    mask = (frames[:, None] & moving[None])[None]
    out["all"] = tapvid3d_metrics(pr, gt, mask, K, scaling="none", per_clip=True)["average_pts_within_thresh"].item() if mask.any() else float("nan")
    return out


def run_scene(job):
    seed, models, home, cutoffs, test = job
    if not pb.isConnected():
        pb.connect(pb.DIRECT)
    scene = make_scene(seed, models, Path(home), cutoffs)
    truth_all = points_world(scene, scene["poses"])
    result = {}
    for k in cutoffs:
        truth = truth_all[k:]
        rng = np.random.default_rng([seed, k])
        result[k] = {}
        if test == "ensemble":
            result[k] = ensemble_scores(scene, k, Path(home), truth, truth_all, rng)
        for rung in RUNGS if test == "parts" else ():
            if rung == "baseline_still":
                pred = np.repeat(truth[:1], len(truth), 0)
            elif rung == "baseline_constant_speed":
                step = truth_all[k] - truth_all[k - 1]
                pred = truth[:1] + np.arange(len(truth))[:, None, None] * step[None]
            else:
                pred = np.concatenate([truth[:1], points_world(scene, replay(scene, k, rung, Path(home), rng))])
            result[k][rung] = scores(pred, truth, scene, k)
        for kind in ("still", "thrown"):
            result[k][f"seen_{kind}"] = float(np.mean([t["seen"][k].mean() for t in scene["things"] if t["kind"] == kind]))
    return seed, result


def pick_models(seed, catalog):
    rng = np.random.default_rng([seed, 1])
    still, thrown = rng.integers(3, 7), rng.integers(1, 4)
    names = rng.choice(len(catalog), still + thrown, replace=False)
    return [("still" if i < still else "thrown", catalog[n]) for i, n in enumerate(names)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=int, default=100)
    p.add_argument("--cutoffs", type=int, nargs="+", default=[6, 15])
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--test", choices=["parts", "ensemble"], default="ensemble")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    assets = json.load(urllib.request.urlopen(GSO))["assets"]
    catalog = []
    for name, a in sorted(assets.items()):
        bounds = np.array(a["kwargs"]["bounds"])
        longest = float((bounds[1] - bounds[0]).max())
        if LONGEST[0] <= longest <= LONGEST[1]:
            catalog.append((name, longest, float(a["metadata"]["volume"])))
    jobs = [(s, pick_models(s, catalog), args.home, args.cutoffs, args.test) for s in range(args.scenes)]
    for _, models, _, _, _ in jobs:
        for _, (name, _, _) in models:
            fetch(name, Path(args.home))
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = dict(pool.map(run_scene, jobs))
    Path(args.out).write_text(json.dumps(results))
    for k in args.cutoffs:
        seen = {kind: np.mean([results[s][k][f"seen_{kind}"] for s in results]) for kind in ("still", "thrown")}
        n = sum(not np.isnan(results[s][k]["true"]["all"]) for s in results)
        print(f"cutoff frame {k} ({k / FPS:.2f} s), {n} scenes with moving points, surface seen by then: still {seen['still']:.2f}, thrown {seen['thrown']:.2f}")
        print(f"  {'rung':28}" + "".join(f"{h:>16}" for h in ["all", *HORIZONS]))
        for rung in [r for r in results[next(iter(results))][k] if not r.startswith("seen_")]:
            row = f"  {rung:28}"
            for h in ["all", *HORIZONS]:
                v = torch.tensor([results[s][k][rung].get(h, float("nan")) for s in results])
                row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
            print(row)


if __name__ == "__main__":
    main()
