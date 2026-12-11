import argparse
import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as pb
from scipy.spatial.transform import Rotation

from genpoint3d.engine import Body, Search, Seen, Simulator, Unstable, World, engine, gap
from genpoint3d.engine.Simulator import STEP_HZ
from genpoint3d.harness import score as harness
from genpoint3d.harness.clips import load, split
from genpoint3d.tools.kubric_models import KUBASIC, fetch

KUBRIC_FPS, KUBRIC_STEP_HZ, KUBRIC_GRAVITY = 12, 240, np.array([0.0, 0.0, -10.0])
FLOOR_FRICTION, FLOOR_BOUNCE = 0.3, 0.5
FREE_FLIGHT, NUDGE = 1e-4, 1e-4
SHAPE_NOISE, SEEN_POSITION_NOISE, SEEN_ROTATION_NOISE = 0.01, 0.01, 0.01
CONDITIONS = ("state", "state_shape", "state_shape_seen_poses")
SEARCH_STILL, SEARCH_SPIN = 0.05, 0.1
RESTART_ROLLING, RESTART_SPINNING = 0.0006, 0.003


def kubric_bullet(home):
    pb.resetSimulation()
    pb.setPhysicsEngineParameter(restitutionVelocityThreshold=0.0, warmStartingFactor=0.0, useSplitImpulse=True, contactSlop=0.0,
                                 enableConeFriction=False, deterministicOverlappingPairs=True)
    pb.setGravity(*KUBRIC_GRAVITY)
    pb.setTimeStep(1 / KUBRIC_STEP_HZ)
    floor = pb.loadURDF(str(fetch("dome", home, KUBASIC) / "object.urdf"), useFixedBase=True, useMaximalCoordinates=True)
    pb.changeDynamics(floor, -1, contactProcessingThreshold=0)
    pb.changeDynamics(floor, -1, lateralFriction=FLOOR_FRICTION)
    pb.changeDynamics(floor, -1, restitution=FLOOR_BOUNCE)
    return floor


def scale_factor(name, longest, home):
    bounds = np.array(json.loads((fetch(name, home) / "data.json").read_text())["kwargs"]["bounds"])
    return longest / (bounds[1] - bounds[0]).max()


def bullet_bodies(labels, home):
    kubric_bullet(home)
    ids = []
    for name, longest, mass, friction, bounce in zip(labels["asset"], labels["scale"], labels["mass"], labels["friction"], labels["restitution"]):
        i = pb.loadURDF(str(fetch(name, home) / "object.urdf"), globalScaling=scale_factor(name, longest, home), useMaximalCoordinates=True)
        pb.changeDynamics(i, -1, contactProcessingThreshold=0)
        pb.changeDynamics(i, -1, mass=float(mass))
        pb.changeDynamics(i, -1, lateralFriction=float(friction), restitution=float(bounce))
        ids.append(i)
    return ids


def pieces(name, longest, home):
    found = []
    for line in (fetch(name, home) / "collision_geometry.obj").read_text().splitlines():
        word = line.split()
        if word[:1] == ["o"]:
            found.append([])
        elif word[:1] == ["v"]:
            found[-1].append([float(x) for x in word[1:4]])
    return tuple(np.array(p) * scale_factor(name, longest, home) for p in found)


def pose_of(position, quaternion_wxyz):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(np.roll(quaternion_wxyz, -1)).as_matrix()
    pose[:3, 3] = position
    return pose


def label_poses(labels):
    return np.stack([np.stack([pose_of(p, q) for p, q in zip(labels["positions"][:, t].astype(np.float64), labels["quaternions"][:, t].astype(np.float64))])
                     for t in range(labels["positions"].shape[1])])


def ballistic(start, speed, frames, step_hz=KUBRIC_STEP_HZ, fps=KUBRIC_FPS, gravity=KUBRIC_GRAVITY):
    n, h = step_hz // fps, 1 / step_hz
    steps = np.arange(frames)[:, None] * n
    return start + speed * steps * h + gravity * h * h * steps * (steps + 1) / 2


def inertia(poses, speeds, spins, supported, frames, step_hz, fps, gravity):
    out = np.repeat(poses[None], frames, 0)
    times = np.arange(frames) / fps
    for b in range(len(poses)):
        out[:, b, :3, 3] = ballistic(poses[b, :3, 3], speeds[b], frames, step_hz, fps, 0 * gravity if supported[b] else gravity)
        out[:, b, :3, :3] = Rotation.from_rotvec(times[:, None] * spins[b]).as_matrix() @ poses[b, :3, :3]
    return out


def estimated_state(poses, frame):
    n, h = KUBRIC_STEP_HZ // KUBRIC_FPS, 1 / KUBRIC_STEP_HZ
    frame_time = n * h
    before, after = (frame, frame + 1) if frame == 0 else (frame - 1, frame + 1)
    x = poses[[before, frame, after], :, :3, 3]
    second = (x[2] - 2 * x[1] + x[0]) if frame else (poses[2, :, :3, 3] - 2 * poses[1, :, :3, 3] + poses[0, :, :3, 3])
    free = np.linalg.norm(second - KUBRIC_GRAVITY * frame_time ** 2, axis=-1) < FREE_FLIGHT
    turn = Rotation.from_matrix(poses[after, :, :3, :3] @ np.swapaxes(poses[before, :, :3, :3], 1, 2)).as_rotvec() / ((after - before) * frame_time)
    if frame == 0:
        flying = (x[2] - x[1]) / frame_time - KUBRIC_GRAVITY * h * (n + 1) / 2
        touching = (x[2] - x[1]) / frame_time
    else:
        flying = (x[2] - x[0]) / (2 * frame_time) - KUBRIC_GRAVITY * h / 2
        touching = (x[2] - x[0]) / (2 * frame_time)
    return np.where(free[:, None], flying, touching), turn, free


def state(data, name, poses, frame, speeds):
    if speeds == "estimated":
        return estimated_state(poses, frame)[:2]
    s = np.load(data / "movi_states" / f"{name}.npz")
    if not np.allclose(s["positions"][:, frame], poses[frame, :, :3, 3], atol=1e-6):
        raise ValueError(f"{name}: movi_states holds other bodies than movi_objects")
    return s["velocities"][:, frame].astype(np.float64), s["angular_velocities"][:, frame].astype(np.float64)


def first_contacts(poses, speed):
    frames = len(poses)
    positions = poses[:, :, :3, 3].transpose(1, 0, 2)
    contact = np.full(len(positions), frames)
    free = estimated_state(poses, 0)[2]
    for i in range(len(positions)):
        if not free[i]:
            contact[i] = 0
            continue
        off = np.linalg.norm(ballistic(positions[i, 0], speed[i], frames) - positions[i], axis=-1) > FREE_FLIGHT
        if off.any():
            contact[i] = int(off.argmax())
    return contact


def no_solver_memory(bodies):
    return np.zeros((bodies, 2, 3))


def pybullet_memory_unknown(bodies):
    return np.zeros((bodies, 2, 3))


def true_world(labels, home, poses, speeds, spins, solver_memory, frame):
    ids = bullet_bodies(labels, home)
    bodies = []
    for k, i in enumerate(ids):
        info = pb.getDynamicsInfo(i, -1)
        if np.abs(info[3]).max() > 1e-9:
            raise ValueError(f"{labels['asset'][k]}: its centre of mass is off its frame by {info[3]}")
        bodies.append(Body(pieces(labels["asset"][k], labels["scale"][k], home), float(info[0]), np.diag(info[2]), np.zeros(3),
                           float(labels["friction"][k]), float(labels["restitution"][k]), 0.0, 0.0, poses[frame, k], speeds[k], spins[k], *solver_memory[k]))
    return World(tuple(bodies), FLOOR_FRICTION, FLOOR_BOUNCE, 0.0, 0.0, KUBRIC_GRAVITY, KUBRIC_FPS)


def bullet_play(labels, home, poses, speeds, spins, frame, frames):
    ids = bullet_bodies(labels, home)
    for k, i in enumerate(ids):
        pose = poses[frame, k]
        pb.resetBasePositionAndOrientation(i, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
        pb.resetBaseVelocity(i, speeds[k], spins[k])
    played = np.zeros((frames, len(ids), 4, 4))
    velocity = np.zeros((frames, len(ids), 2, 3))
    for f in range(frames):
        for k, i in enumerate(ids):
            position, orientation = pb.getBasePositionAndOrientation(i)
            played[f, k] = pose_of(position, np.roll(orientation, 1))
            velocity[f, k] = pb.getBaseVelocity(i)
        for _ in range(KUBRIC_STEP_HZ // KUBRIC_FPS):
            pb.stepSimulation()
    return played, velocity


def nudged(world, rng, metres):
    bodies = []
    for b in world.bodies:
        direction = rng.normal(size=3)
        pose = b.pose.copy()
        pose[:3, 3] += metres * direction / np.linalg.norm(direction)
        bodies.append(replace(b, pose=pose))
    return replace(world, bodies=tuple(bodies))


def body_points(raw, truth, poses):
    segment = raw["segment"][truth.points]
    traj = raw["traj_3d"][truth.points].astype(np.float64)
    owner = segment - 1
    local = np.zeros((len(owner), 3))
    on_body = owner >= 0
    pose = poses[0, owner[on_body]]
    local[on_body] = np.einsum("nji,nj->ni", pose[:, :3, :3], traj[on_body, 0] - pose[:, :3, 3])
    return owner, local, traj


def carried(poses, owner, local, traj, start):
    world = traj.transpose(1, 0, 2).copy()
    on_body = owner >= 0
    pose = poses[:, owner[on_body]]
    world[start:, on_body] = (pose[start:, :, :3, :3] @ local[on_body][None, :, :, None])[..., 0] + pose[start:, :, :3, 3]
    return world


def scored(world_points, truth, extra):
    pred = harness.transform(world_points, truth.world_to_cam[0][None])
    out = harness.score(pred, truth.visible, truth.world_to_cam, truth, "true", False)
    first = harness.to_first_camera(truth.tracks, truth.world_to_cam)
    reach = np.where(truth.visible & harness.given_frames(truth), np.abs(truth.tracks[..., 2]), np.linalg.norm(truth.tracks, axis=-1))
    for name, mask in extra.items():
        out[name] = harness.apd(pred, first, mask, reach, truth)
        out[f"{name}_n"] = int(mask.sum())
    return out


def scene(name, data, home, speeds):
    labels = np.load(data / "movi_objects" / f"{name}.npz")
    clip, truth = load(data / "kubric" / name, "true", "forecasting")
    raw = np.load(data / "kubric" / name / f"{name}.npy", allow_pickle=True).item()
    poses = label_poses(labels)
    speed, spin = state(data, name, poses, 0, speeds)
    contact = first_contacts(poses, speed)
    owner, local, traj = body_points(raw, truth, poses)
    world_truth = harness.to_first_camera(truth.tracks, truth.world_to_cam)
    static = harness.masks(truth, world_truth)["static"]
    frame = np.arange(clip.length)[:, None]
    body_contact = np.where(owner >= 0, contact[np.maximum(owner, 0)], -1)[None]
    on_moving = ~static & (owner >= 0)[None]
    masks = {"moving_before_contact": on_moving & (frame < body_contact), "moving_after_contact": on_moving & (frame >= body_contact),
             "moving_future": on_moving & (frame >= truth.given)}
    return dict(labels=labels, truth=truth, poses=poses, speed=speed, spin=spin, source=speeds, contact=contact, owner=owner, local=local, traj=traj, masks=masks,
                fit_error=float(np.abs(carried(poses, owner, local, traj, 0) - traj.transpose(1, 0, 2)).max()))


def run_ceiling(job):
    name, data, home, speeds = job[0], job[1], Path(job[2]), job[3]
    if not pb.isConnected():
        pb.connect(pb.DIRECT)
    s = scene(name, Path(data), Path(home), speeds)
    labels, poses, truth, k, frames = s["labels"], s["poses"], s["truth"], s["truth"].given, len(s["poses"])
    speed, spin = s["speed"], s["spin"]
    rng = np.random.default_rng(0)
    out = {"bodies": len(poses[0]), "flying_at_start": int((s["contact"] > 0).sum()), "first_contact": s["contact"].tolist(), "fit_error": s["fit_error"],
           "state": s["source"]}
    track = lambda played, start: scored(carried(played, s["owner"], s["local"], s["traj"], start), truth, s["masks"])
    seconds = {}
    start = time.time()
    bullet, _ = bullet_play(labels, home, poses, speed, spin, 0, frames)
    seconds["bullet_from_0"] = time.time() - start
    out["bullet_from_0"] = track(bullet, 0)
    error = np.linalg.norm(bullet[:, :, :3, 3] - poses[:, :, :3, 3], axis=-1)
    out["bullet_error_m"] = {"flying": error[:, s["contact"] > 0].max(1).tolist() if (s["contact"] > 0).any() else None,
                             "touching": error[:, s["contact"] == 0].max(1).tolist() if (s["contact"] == 0).any() else None}
    cut_speed, cut_spin = state(Path(data), name, poses, k, speeds)
    bullet_cut, _ = bullet_play(labels, home, poses, cut_speed, cut_spin, k, frames - k)
    out["bullet_from_cutoff"] = track(np.concatenate([poses[:k], bullet_cut]), k)
    nudge = poses.copy()
    nudge[0, :, :3, 3] += NUDGE * (lambda d: d / np.linalg.norm(d, axis=1, keepdims=True))(rng.normal(size=(len(poses[0]), 3)))
    out["bullet_nudged_0.1mm"] = track(bullet_play(labels, home, nudge, speed, spin, 0, frames)[0], 0)
    world = true_world(labels, home, poses, speed, spin, no_solver_memory(len(speed)), 0)
    simulator = Simulator(world)
    start = time.time()
    mujoco = simulator.play(world, frames)
    seconds["mujoco_from_0"] = time.time() - start
    out["mujoco_from_0"] = track(mujoco, 0)
    error = np.linalg.norm(mujoco[:, :, :3, 3] - poses[:, :, :3, 3], axis=-1)
    out["mujoco_error_m"] = {"flying": error[:, s["contact"] > 0].max(1).tolist() if (s["contact"] > 0).any() else None,
                             "touching": error[:, s["contact"] == 0].max(1).tolist() if (s["contact"] == 0).any() else None}
    out["mujoco_nudged_0.1mm"] = track(simulator.play(nudged(world, rng, NUDGE), frames), 0)
    cut_world = true_world(labels, home, poses, cut_speed, cut_spin, pybullet_memory_unknown(len(cut_speed)), k)
    out["mujoco_from_cutoff"] = track(np.concatenate([poses[:k], simulator.play(cut_world, frames - k)]), k)
    out["seconds"] = seconds
    return name, out


def noisy_start(world, bodies, search, rng):
    out = list(world.bodies)
    for i in bodies:
        b = out[i]
        u = rng.uniform(-1, 1, 15)
        turn = Rotation.from_rotvec(search.rotation * u[12:15]).as_matrix()
        pose = np.eye(4)
        pose[:3, :3] = turn @ b.pose[:3, :3]
        pose[:3, 3] = b.pose[:3, 3] + search.position * u[9:12]
        ratio = np.exp(search.log_mass * u[0])
        out[i] = replace(b, mass=b.mass * ratio, inertia_about_centre=b.inertia_about_centre * ratio, friction=float(np.clip(b.friction + search.friction * u[1], 0, 2)),
                         bounce=float(np.clip(b.bounce + search.bounce * u[2], 0, 1)), centre_speed=b.centre_speed + search.speed * u[3:6],
                         spin=b.spin + search.spin * u[6:9], pose=pose)
    return replace(world, bodies=tuple(out))


def noisy_shapes(world, bodies, rng):
    out = list(world.bodies)
    for i in bodies:
        b = out[i]
        size = (np.concatenate(b.pieces).max(0) - np.concatenate(b.pieces).min(0)).max()
        moved = []
        for piece in b.pieces:
            direction = rng.normal(size=piece.shape)
            moved.append(piece + SHAPE_NOISE * size * direction / np.linalg.norm(direction, axis=1, keepdims=True))
        out[i] = replace(b, pieces=tuple(moved))
    return replace(world, bodies=tuple(out))


def seen_of(s, poses, rng, noisy):
    k = s["truth"].given
    on_body = s["owner"] >= 0
    owner, local = s["owner"][on_body], s["local"][on_body]
    pose = poses[:k].copy()
    if noisy:
        turns = Rotation.from_rotvec(rng.normal(size=(k * pose.shape[1], 3)) * SEEN_ROTATION_NOISE).as_matrix().reshape(k, -1, 3, 3)
        pose[..., :3, :3] = turns @ pose[..., :3, :3]
        pose[..., :3, 3] += rng.normal(size=pose[..., :3, 3].shape) * SEEN_POSITION_NOISE
    pose = pose[:, owner]
    tracks = (pose[..., :3, :3] @ local[None, :, :, None])[..., 0] + pose[..., :3, 3]
    return Seen(local, owner, tracks, s["truth"].visible[:k][:, on_body])


def value_errors(world, truth, bodies):
    w, t = [world.bodies[i] for i in bodies], [truth.bodies[i] for i in bodies]
    return dict(mass=float(np.mean([abs(a.mass / b.mass - 1) for a, b in zip(w, t)])), friction=float(np.mean([abs(a.friction - b.friction) for a, b in zip(w, t)])),
                bounce=float(np.mean([abs(a.bounce - b.bounce) for a, b in zip(w, t)])), speed=float(np.mean([np.linalg.norm(a.centre_speed - b.centre_speed) for a, b in zip(w, t)])),
                spin=float(np.mean([np.linalg.norm(a.spin - b.spin) for a, b in zip(w, t)])), position=float(np.mean([np.linalg.norm(a.pose[:3, 3] - b.pose[:3, 3]) for a, b in zip(w, t)])))


def engine_target(s, played):
    truth = s["truth"]
    points = carried(played, s["owner"], s["local"], s["traj"], 0)
    target = replace(truth, tracks=harness.transform(points, truth.world_to_cam))
    world_truth = harness.to_first_camera(target.tracks, target.world_to_cam)
    static = harness.masks(target, world_truth)["static"]
    masks = dict(s["masks"])
    on_moving = ~static & (s["owner"] >= 0)[None]
    masks["moving_future"] = on_moving & (np.arange(len(points))[:, None] >= truth.given)
    return dict(s, truth=target, poses=played, traj=points.transpose(1, 0, 2), masks=masks)


def played(simulator, world, frames):
    try:
        return simulator.play(world, frames)
    except Unstable:
        return None


def outcome(simulator, world, s, k, seen, track):
    whole, upto = played(simulator, world, len(s["poses"])), played(simulator, world, k)
    if whole is None or upto is None:
        return dict(apd={c: float("nan") for c in COLUMNS} | {f"{c}_n": 0 for c in COLUMNS}, fit_mm=float("nan"), unstable=1)
    return dict(apd=track(whole), fit_mm=1000 * gap(upto, seen), unstable=0)


def run_search(job):
    name, data, home, speeds, plays = job[0], job[1], Path(job[2]), job[3], job[4]
    if not pb.isConnected():
        pb.connect(pb.DIRECT)
    kubric = scene(name, Path(data), Path(home), speeds)
    k, frames = kubric["truth"].given, len(kubric["poses"])
    world = true_world(kubric["labels"], home, kubric["poses"], kubric["speed"], kubric["spin"], no_solver_memory(len(kubric["speed"])), 0)
    search = Search(plays=plays, still_metres=SEARCH_STILL, spin=SEARCH_SPIN)
    simulator = Simulator(world)
    targets = {"kubric": kubric, "mujoco": engine_target(kubric, simulator.play(world, frames))}
    out = {}
    for target, s in targets.items():
        poses = s["poses"]
        moving = np.nonzero(np.linalg.norm(poses[:k, :, :3, 3] - poses[:1, :, :3, 3], axis=-1).max(0) > search.still_metres)[0]
        track = lambda played: scored(carried(played, s["owner"], s["local"], s["traj"], 0), s["truth"], s["masks"])
        out[f"{target}/moving_bodies"] = len(moving)
        out[f"{target}/true"] = outcome(simulator, world, s, k, seen_of(s, poses, None, False), track)
        for condition in CONDITIONS:
            rng = np.random.default_rng([int(name), 7])
            start_world = noisy_start(world, moving, search, rng)
            if "shape" in condition:
                start_world = noisy_shapes(start_world, moving, rng)
            seen = seen_of(s, poses, rng, "seen_poses" in condition)
            noisy = Simulator(start_world)
            out[f"{target}/{condition}/no_search"] = dict(outcome(noisy, start_world, s, k, seen, track), errors=value_errors(start_world, world, moving))
            begin = time.time()
            found = engine(start_world, seen, replace(search, seed=int(name)))
            out[f"{target}/{condition}/search"] = dict(outcome(noisy, found, s, k, seen, track), errors=value_errors(found, world, moving), seconds=time.time() - begin)
    return name, out


COLUMNS = (*harness.MASKS, "moving_before_contact", "moving_after_contact", "moving_future")


def table(rows):
    lines = [f"{'':40}" + "".join(f"{c:>24}" for c in COLUMNS)]
    for label, per_clip in rows.items():
        cells = []
        for c in COLUMNS:
            v = [x[c] for x in per_clip]
            cells.append(f"{harness.mean(v):.3f}+-{harness.spread(v):.3f} n={sum(x[c + '_n'] for x in per_clip)}")
        lines.append(f"{label:40}" + "".join(f"{x:>24}" for x in cells))
    return "\n".join(lines)


def print_ceiling(results):
    r = list(results.values())
    print(f"{len(r)} clips, {np.mean([x['bodies'] for x in r]):.1f} bodies a clip, {np.mean([x['flying_at_start'] for x in r]):.1f} flying at frame 0; "
          f"labels fit the tracks to {max(x['fit_error'] for x in r) * 1000:.2f} mm; speeds and spins: {sorted({x['state'] for x in r})}")
    keys = ("bullet_from_0", "bullet_nudged_0.1mm", "bullet_from_cutoff", "mujoco_from_0", "mujoco_nudged_0.1mm", "mujoco_from_cutoff")
    print(table({k: [x[k] for x in r] for k in keys}))
    for engine_name in ("bullet", "mujoco"):
        for kind in ("flying", "touching"):
            error = np.array([x[f"{engine_name}_error_m"][kind] for x in r if x[f"{engine_name}_error_m"][kind] is not None])
            print(f"{engine_name} from frame 0, bodies {kind} at frame 0, worst position error per frame, median over clips, mm: " + " ".join(f"{v:.2g}" for v in np.median(error, 0) * 1000))
    print("seconds: " + ", ".join(f"{k} {np.mean([x['seconds'][k] for x in r]):.1f}" for k in r[0]["seconds"]))


def print_search(results):
    r = list(results.values())
    for target in ("kubric", "mujoco"):
        print(f"truth from {target}: {len(r)} clips, {np.mean([x[f'{target}/moving_bodies'] for x in r]):.1f} moving bodies a clip fitted")
        rows = {"true world, no search": [x[f"{target}/true"]["apd"] for x in r]}
        for condition in CONDITIONS:
            for method in ("no_search", "search"):
                rows[f"{condition}/{method}"] = [x[f"{target}/{condition}/{method}"]["apd"] for x in r]
        print(table(rows))
        print(f"{'':40}{'fit mm':>10}" + "".join(f"{v:>10}" for v in ("mass", "friction", "bounce", "speed", "spin", "position")) + f"{'seconds':>10}")
        print(f"{'true world, no search':40}{np.nanmean([x[f'{target}/true']['fit_mm'] for x in r]):10.2f}   unstable: {sum(x[f'{target}/true']['unstable'] for x in r)}")
        for condition in CONDITIONS:
            for method in ("no_search", "search"):
                x = [y[f"{target}/{condition}/{method}"] for y in r]
                print(f"{condition + '/' + method:40}{np.nanmean([y['fit_mm'] for y in x]):10.2f}" + "".join(f"{np.mean([y['errors'][v] for y in x]):10.3f}" for v in ("mass", "friction", "bounce", "speed", "spin", "position"))
                      + f"{np.mean([y.get('seconds', 0) for y in x]):10.1f}   unstable plays left out: {sum(y['unstable'] for y in x)}")
        for condition in CONDITIONS:
            diff = [x[f"{target}/{condition}/search"]["apd"]["moving_future"] - x[f"{target}/{condition}/no_search"]["apd"]["moving_future"] for x in r]
            diff = [d for d in diff if not np.isnan(d)]
            print(f"paired future APD of moving points, search minus no search, {condition}: {harness.mean(diff):+.3f}+-{harness.spread(diff):.3f}, clips better/worse {sum(d > 0 for d in diff)}/{sum(d < 0 for d in diff)}")
        print()


SPANS = (1, 3, 6, 12)
MOVING_SPEED, MOVING_SPIN = 0.05, 0.5
FILLS = ("hold", "ballistic", "ballistic_gravity_off_when_touching", "engine")
WORLDS = ("true", "noisy_start", "noisy")


def point_hits(pred, truth, per_px):
    error = np.linalg.norm(pred - truth, axis=-1)
    return np.mean([error < h * per_px for h in harness.THRESHOLDS], 0)


def at_frame(world, play, frame):
    return replace(world, bodies=tuple(replace(b, pose=play.poses[frame, i], centre_speed=play.centre_speeds[frame, i], spin=play.spins[frame, i],
                                               acceleration=play.accelerations[frame, i], spin_acceleration=play.spin_accelerations[frame, i])
                                       for i, b in enumerate(world.bodies)))


def fills(world, simulator, supported, frames):
    poses = np.stack([b.pose for b in world.bodies])
    speeds, spins = np.stack([b.centre_speed for b in world.bodies]), np.stack([b.spin for b in world.bodies])
    law = lambda support: inertia(poses, speeds, spins, support, frames, STEP_HZ, world.fps, world.gravity)
    engine_play = played(simulator, world, frames)
    if engine_play is None:
        return None
    return {"hold": np.repeat(poses[None], frames, 0), "ballistic": law(np.zeros(len(poses), bool)),
            "ballistic_gravity_off_when_touching": law(supported), "engine": engine_play}


def run_hidden(job):
    name, data, home, speeds = job[0], job[1], Path(job[2]), job[3]
    if not pb.isConnected():
        pb.connect(pb.DIRECT)
    kubric = scene(name, Path(data), Path(home), speeds)
    labels, k, frames = kubric["labels"], kubric["truth"].given, len(kubric["poses"])
    world = true_world(labels, home, kubric["poses"], kubric["speed"], kubric["spin"], no_solver_memory(len(kubric["speed"])), 0)
    simulator = Simulator(world)
    out = {}
    cut_speed, cut_spin = state(Path(data), name, kubric["poses"], k, speeds)
    cut_world = true_world(labels, home, kubric["poses"], cut_speed, cut_spin, pybullet_memory_unknown(len(cut_speed)), k)
    free_at_cut = estimated_state(kubric["poses"], k)[2]
    kubric_track = lambda filled: scored(carried(np.concatenate([kubric["poses"][:k], filled]), kubric["owner"], kubric["local"], kubric["traj"], k), kubric["truth"], kubric["masks"])["moving_future"]
    cut_poses = kubric["poses"][k]
    kubric_law = lambda support: inertia(cut_poses, cut_speed, cut_spin, support, frames - k, KUBRIC_STEP_HZ, KUBRIC_FPS, KUBRIC_GRAVITY)
    out["kubric_from_cutoff"] = {"hold": kubric_track(np.repeat(cut_poses[None], frames - k, 0)), "ballistic": kubric_track(kubric_law(np.zeros(len(cut_poses), bool))),
                                 "ballistic_gravity_off_when_touching": kubric_track(kubric_law(~free_at_cut)), "engine": kubric_track(simulator.play(cut_world, frames - k))}
    truth = simulator.play_motion(world, frames)
    poses, centre_speeds, spins, touching = truth.poses, truth.centre_speeds, truth.spins, truth.touching
    s = engine_target(kubric, poses)
    truth_points = s["traj"].transpose(1, 0, 2)
    static = harness.masks(s["truth"], harness.to_first_camera(s["truth"].tracks, s["truth"].world_to_cam))["static"][0]
    reach = np.linalg.norm(s["truth"].tracks, axis=-1)
    focal = np.sqrt(s["truth"].intrinsics[0, 0] * s["truth"].intrinsics[1, 1]) * harness.SHORT_SIDE / min(s["truth"].size)
    per_px = reach / focal
    points_of = [np.nonzero((s["owner"] == b) & ~static)[0] for b in range(len(world.bodies))]
    longest = max(SPANS)
    hits = {}
    unstable = 0
    for start in range(frames - longest):
        moving = np.nonzero((np.linalg.norm(centre_speeds[start], axis=-1) > MOVING_SPEED) | (np.linalg.norm(spins[start], axis=-1) > MOVING_SPIN))[0]
        moving = np.array([b for b in moving if len(points_of[b])], int)
        if not len(moving):
            continue
        exact = at_frame(world, truth, start)
        rng = np.random.default_rng([int(name), start])
        start_only = noisy_start(exact, moving, Search(still_metres=SEARCH_STILL, spin=SEARCH_SPIN), rng)
        noisy = noisy_shapes(start_only, moving, rng)
        filled = {"true": fills(exact, simulator, touching[start], longest + 1), "noisy_start": fills(start_only, simulator, touching[start], longest + 1),
                  "noisy": fills(noisy, Simulator(noisy), touching[start], longest + 1)}
        if filled["true"] is None:
            raise Unstable(f"{name}: the true world blew up from frame {start}")
        if filled["noisy"] is None or filled["noisy_start"] is None:
            unstable += 1
            continue
        for w in WORLDS:
            for fill, predicted in filled[w].items():
                pred = carried(predicted, s["owner"], s["local"], s["traj"][:, :longest + 1], 0)
                for span in SPANS:
                    for b in moving:
                        p = points_of[b]
                        contact = "contact" if touching[start:start + span, b].any() else "free"
                        h = point_hits(pred[1:span + 1, p], truth_points[start + 1:start + span + 1, p], per_px[start + 1:start + span + 1, p])
                        cell = hits.setdefault(f"{w}/{fill}/{span}/{contact}", [0.0, 0])
                        cell[0] += float(h.sum())
                        cell[1] += h.size
    out["hidden"] = {key: {"apd": total / count, "n": count} for key, (total, count) in hits.items()}
    out["unstable_noisy_starts"] = unstable
    return name, out


def print_hidden(results):
    r = list(results.values())
    print(f"{len(r)} clips; MuJoCo truth; starts 0..{max(SPANS)} before the end; unstable noisy starts left out: {sum(x['unstable_noisy_starts'] for x in r)}")
    columns = [(span, contact) for span in SPANS for contact in ("free", "contact")]
    print(f"{'hidden span (frames) / contact in span':48}" + "".join(f"{f'{span} {contact}':>27}" for span, contact in columns))
    for w in WORLDS:
        for fill in FILLS if w != "noisy_start" else ("engine",):
            cells = []
            for span, contact in columns:
                v = [x["hidden"][f"{w}/{fill}/{span}/{contact}"]["apd"] for x in r if f"{w}/{fill}/{span}/{contact}" in x["hidden"]]
                n = sum(x["hidden"].get(f"{w}/{fill}/{span}/{contact}", {"n": 0})["n"] for x in r)
                cells.append(f"{harness.mean(v):.3f}+-{harness.spread(v):.3f} n={n}")
            print(f"{w + ' world, ' + fill:48}" + "".join(f"{c:>27}" for c in cells))
    print("Kubric from frame 18, future APD of moving points, mean +- spread over clips:")
    for fill in FILLS:
        v = [x["kubric_from_cutoff"][fill] for x in r]
        print(f"  {fill:40}{harness.mean(v):.3f}+-{harness.spread(v):.3f}")


RESTART_FRAMES = (1, 12)


def run_restart(job):
    name, data, home, speeds = job[0], job[1], Path(job[2]), job[3]
    if not pb.isConnected():
        pb.connect(pb.DIRECT)
    kubric = scene(name, Path(data), Path(home), speeds)
    frames = len(kubric["poses"])
    kubric_world = true_world(kubric["labels"], home, kubric["poses"], kubric["speed"], kubric["spin"], no_solver_memory(len(kubric["speed"])), 0)
    world = replace(kubric_world, floor_rolling=RESTART_ROLLING, floor_spinning=RESTART_SPINNING,
                    bodies=tuple(replace(b, rolling=RESTART_ROLLING, spinning=RESTART_SPINNING) for b in kubric_world.bodies))
    simulator = Simulator(world)
    truth = simulator.play_motion(world, frames)
    s = engine_target(kubric, truth.poses)
    out = {}
    for start in RESTART_FRAMES:
        full = at_frame(world, truth, start)
        without = replace(full, bodies=tuple(replace(b, acceleration=np.zeros(3), spin_acceleration=np.zeros(3)) for b in full.bodies))
        for label, restart in (("full", full), ("no_solver_memory", without)):
            again = np.concatenate([truth.poses[:start], simulator.play(restart, frames - start)])
            out[f"{label}_from_{start}"] = dict(apd=scored(carried(again, s["owner"], s["local"], s["traj"], 0), s["truth"], s["masks"])["moving_future"],
                                                worst_mm_next_frame=1000 * float(np.linalg.norm(again[start + 1, :, :3, 3] - truth.poses[start + 1, :, :3, 3], axis=-1).max()))
    return name, out


def print_restart(results):
    r = list(results.values())
    print(f"{len(r)} clips, MuJoCo restarted from its own state, future APD of moving points against its own play")
    for key in r[0]:
        v = [x[key]["apd"] for x in r]
        print(f"  {key:30}{harness.mean(v):.4f}+-{harness.spread(v):.4f}   worst body one frame later {max(x[key]['worst_mm_next_frame'] for x in r):.2g} mm")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", choices=["ceiling", "search", "hidden", "restart"], required=True)
    p.add_argument("--clips", type=int, default=20)
    p.add_argument("--data", default=str(Path.home() / "data/kubric_engine"))
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    p.add_argument("--speeds", choices=["estimated", "labels"], required=True)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--plays", type=int, default=200)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data = Path(args.data)
    names = [c.name for c in split(data, "val") if (data / "movi_objects" / f"{c.name}.npz").exists()][:args.clips]
    run, show = {"ceiling": (run_ceiling, print_ceiling), "search": (run_search, print_search), "hidden": (run_hidden, print_hidden), "restart": (run_restart, print_restart)}[args.test]
    jobs = [(n, args.data, args.home, args.speeds, args.plays) for n in names]
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = dict(pool.map(run, jobs, chunksize=1))
    Path(args.out).write_text(json.dumps(results))
    show(results)


if __name__ == "__main__":
    main()
