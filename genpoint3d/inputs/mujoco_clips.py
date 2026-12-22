"""Step 1, generate data: scenes of scanned objects in real rooms, played by MuJoCo, the truth of the training clips."""

import argparse
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from genpoint3d.inputs.Body import Body
from genpoint3d.inputs.Simulator import Simulator, pair
from genpoint3d.inputs.World import World
from genpoint3d.evaluate.score import STATIC_M
from genpoint3d.inputs.catalogue import CATEGORY_BOUNCE, CATEGORY_MASS, FURNITURE, ROOMS
from genpoint3d.data.kubric_models import fetch

HERE = Path(__file__).parent
GSO = "https://storage.googleapis.com/kubric-public/assets/GSO/GSO.json"
HDRI = "https://storage.googleapis.com/kubric-public/assets/HDRI_haven/HDRI_haven.json"
KINDS = ("movi", "out_and_back", "hit_hidden")
SPLITS = ("train", "val", "test")
FPS, PLAY_S, RENDER_S, SETTLE_S, RESTART_S = 15, 8.0, 4.0, 2.0, 2.0
PLAY, RENDER, SETTLE, RESTART = round(PLAY_S * FPS), round(RENDER_S * FPS), round(SETTLE_S * FPS), round(RESTART_S * FPS)
GRAVITY = np.array([0.0, 0.0, -9.81])
LONGEST, TEST_FRACTION, VAL_FRACTION = (0.05, 0.4), 0.1, 0.1
FRICTION, SHOE_FRICTION = ((0.25, 0.55), (0.55, 0.9)), ((0.7, 1.0), (0.4, 0.7))
TAIL_SHARE, TOSS_SHARE = 0.1, 0.8
ROLLING, SPINNING = (0.0002, 0.001), (0.001, 0.005)
FLOOR_FRICTION, FLOOR_BOUNCE, FURNITURE_FRICTION, FURNITURE_BOUNCE = (0.3, 0.6), 0.5, (0.3, 0.7), (0.05, 0.3)
FOV = (45.0, 85.0)
LIFT, PARKED, TRIES, SCENE_TRIES, THROWS = 0.005, 100.0, 100, 80, 80
FURNITURE_STILL, HIT_MOVE, HIT_SPAN_S, MISS_SHARE, SEEN_THROW_S = 1e-3, 0.02, 0.1, 0.3, 0.1
SPOT_FREE, STAND_CLEAR, BODY_CLEAR, CEILING_CLEAR = 0.8, 0.2, 0.03, 2.0
REACH, EYE_HEIGHT, CROUCH_HEIGHT, STANDING_SHARE = (0.6, 2.2), (1.0, 1.7), (1.2, 1.5), 0.22
WALK_SPEED, WALK_S, WALK_START_S = (0.15, 0.4), (1.0, 2.5), (0.0, 1.0)
STEP_HZ, STEP_BOB, STEP_SWAY, STRIDE_SPEED = (1.6, 2.0), 0.02, 0.01, 0.4
SHAKE_DEG_S, ROLL_DEG, SHAKE_SMOOTH_S, SHAKE_MOVE_CAP, TUM_GAP_S, TUM_RATE = (1.5, 5.0), (-2.0, 2.0), 0.3, 0.012, 0.05, 100.0
OBJECTS_BELOW_CENTRE = (0.1, 0.25)
AWAY_TURN, AWAY_LIFT, AWAY_START_S, TURN_S, HOLD_S, BACK_SHORT = (40.0, 65.0), (5.0, 20.0), (0.0, 0.3), (0.9, 1.4), (0.1, 0.4), (0.8, 1.0)
GLANCE_START_S, GLANCE_TURN_S, GLANCE_HOLD_S, GLANCE_TURN, GLANCE_LIFT = (1.7, 2.1), (0.55, 0.75), (0.2, 0.4), (30.0, 50.0), (3.0, 10.0)
BRISK_SHARE, BRISK_SPEED, BRISK_S, BRISK_START_S, BRISK_REACH = 0.65, (0.35, 0.6), (2.0, 3.0), (-0.8, -0.3), (0.6, 2.8)
EARLY_SHARE, EARLY_VIEWS, EARLY_TURN_S, EARLY_HOLD_S, EARLY_END_S = 0.42, (0.4, 0.65), (0.65, 0.8), (0.0, 0.1), 1.6
FAR_SHARE, FAR_VIEWS, FAR_START_S = 0.06, (0.6, 1.0), (0.0, 0.2)
FASTEST_TURN, FASTEST_LOOK_VIEWS, FASTEST_VIEWS = 140.0, 1.5, 2.1
WALL_REACH, SIDE_TURN, WALK_IN_S = (0.85, 1.15), (25.0, 45.0), (1.3, 2.0)
HIT_EARLIEST_S, HIT_LATEST_S = 0.15, 1.5
SECOND_EVENT_S, QUIET_SPEED, LEAVE_VIEW_S, CONTACT_SPEED = (1.8, 2.8), 0.1, 0.3, 0.02
ON_TOP_SHARE, SCENERY_COUNT, SCENERY_REACH, BACKDROP_SPREAD, TALL, TALL_REACH = 0.3, (1, 3), (0.45, 0.8), 75.0, 0.8, (0.9, 1.3)
SUB_STEPS, SHUTTER = 7, (0.1, 0.45)
PROPS = np.load(HERE / "props.npz")
TUM = sorted((HERE / "tum").glob("freiburg*.txt"))


def draw(rng, ranges):
    main, tail = ranges
    return float(rng.uniform(*(tail if rng.random() < TAIL_SHARE else main)))


def pose(rotation, origin):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, origin
    return out


def seconds(f):
    return f / FPS


def frame(t):
    return int(round(t * FPS))


class Stage:
    def __init__(self, name, rng, skies, fov):
        room = ROOMS[name]
        self.name, self.room = name, room
        free = np.load(HERE / "rooms" / f"{name}_free.npz")
        self.dist, self.cell, self.origin, self.floor_z = free["dist"], float(free["cell"]), free["origin"], float(free["floor_z"])
        ok = np.argwhere(self.dist >= SPOT_FREE)
        ij = ok[rng.integers(len(ok))]
        self.centre = self.origin + (ij + 0.5) * self.cell
        self.spread = min(0.55, float(self.dist[tuple(ij)]) - 0.3)
        self.sky, sky_categories = skies[rng.integers(len(skies))]
        overcast = "overcast" in sky_categories
        self.light = dict(sun_turn_deg=float(rng.uniform(-35, 35)), sun_tilt_deg=float(rng.uniform(-8, 8)),
                          sun_scale=0.0 if overcast else float(rng.uniform(0.6, 2.0)), fill_scale=float(rng.uniform(0.6, 1.4) * (1.6 if overcast else 1.0)),
                          sky_turn_deg=float(rng.uniform(0, 360)))
        self.fov = float(rng.uniform(*fov))
        self.wall = None

    def free_at(self, xy):
        ij = np.floor((xy + self.centre - self.origin) / self.cell).astype(int)
        inside = (ij >= 0).all(1) & (ij < self.dist.shape).all(1)
        out = np.zeros(len(xy))
        out[inside] = self.dist[ij[inside, 0], ij[inside, 1]]
        return out

    def record(self):
        return dict(room=self.name, room_licence=self.room["licence"], spot_in_room=self.centre.tolist(), floor_z=self.floor_z, spread=self.spread,
                    sky=self.sky, sky_licence="CC0 1.0", light=self.light, fov_deg=self.fov)


def object_split(name, ids):
    test = set(np.random.default_rng(42).choice(ids, size=int(round(len(ids) * TEST_FRACTION)), replace=False))
    rest = [i for i in ids if i not in test]
    val = set(np.random.default_rng(43).choice(rest, size=int(round(len(ids) * VAL_FRACTION)), replace=False))
    return "test" if name in test else "val" if name in val else "train"


def manifest(home, url):
    path = home / url.rsplit("/", 1)[1]
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url).read())
    return json.loads(path.read_text())["assets"]


def skies_of(home, split):
    assets = manifest(home, HDRI)
    ids = sorted(assets)
    return [(name, assets[name]["metadata"]["categories"]) for name in ids
            if "outdoor" in assets[name]["metadata"]["categories"] and "night" not in assets[name]["metadata"]["categories"] and object_split(name, ids) == split]


def catalog_of(home, split, longest):
    assets = manifest(home, GSO)
    ids = sorted(assets)
    kept = []
    for name in ids:
        bounds = np.array(assets[name]["kwargs"]["bounds"])
        category = assets[name]["metadata"].get("category")
        if longest[0] <= np.ptp(bounds, 0).max() <= longest[1] and category in CATEGORY_MASS:
            kept.append((name, category, float(assets[name]["metadata"]["volume"])))
    rank = {}
    for category in CATEGORY_MASS:
        volumes = sorted(v for _, c, v in kept if c == category)
        for _, c, v in kept:
            if c == category:
                rank[(c, v)] = (np.searchsorted(volumes, v) + 0.5) / len(volumes)
    return [(name, category, rank[(category, volume)]) for name, category, volume in kept if object_split(name, ids) == split]


def obj_pieces(path):
    found = []
    for line in path.read_text().splitlines():
        word = line.split()
        if word[:1] == ["o"]:
            found.append([])
        elif word[:1] == ["v"]:
            found[-1].append([float(x) for x in word[1:4]])
    return tuple(np.array(p) for p in found)


def still_body(pieces, mass, inertia, centre, friction, bounce, rolling, spinning, at):
    return Body(pieces, mass, inertia, centre, friction, bounce, rolling, spinning, at, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))


def object_mass(rng, category, rank):
    low, high = CATEGORY_MASS[category]
    noise = float(rng.normal(0, 0.15))
    share = np.clip(rank + noise, 0, 1)
    return float(np.exp(np.log(low) + share * (np.log(high) - np.log(low)))), noise


def scanned_body(name, category, rank, home, rng, at):
    folder = fetch(name, home)
    inertial = ET.parse(folder / "object.urdf").find(".//inertial")
    mass, noise = object_mass(rng, category, rank)
    t = {k: float(v) * mass / float(inertial.find("mass").get("value")) for k, v in inertial.find("inertia").attrib.items()}
    inertia = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]], [t["ixz"], t["iyz"], t["izz"]]])
    centre = np.array([float(x) for x in inertial.find("origin").get("xyz").split()])
    body = still_body(obj_pieces(folder / "collision_geometry.obj"), mass, inertia, centre, draw(rng, SHOE_FRICTION if category == "Shoe" else FRICTION), rng.uniform(*CATEGORY_BOUNCE[category]) ** 2 / FLOOR_BOUNCE,
                      float(rng.uniform(*ROLLING)), float(rng.uniform(*SPINNING)), at)
    return body, dict(volume_rank_in_category=float(rank), mass_noise=noise)


def prop_pieces(name):
    return tuple(np.split(PROPS[f"pieces_{name}"], np.cumsum(PROPS[f"piece_sizes_{name}"])[:-1]))


def prop_points(name):
    return PROPS[f"pieces_{name}"]


def prop_body(name, rng, at):
    points = prop_points(name)
    low, high = points.min(0), points.max(0)
    side = high - low
    mass = float(rng.uniform(*FURNITURE[name]["mass"]))
    inertia = mass / 12 * np.diag([side[1] ** 2 + side[2] ** 2, side[0] ** 2 + side[2] ** 2, side[0] ** 2 + side[1] ** 2])
    return still_body(prop_pieces(name), mass, inertia, (low + high) / 2, float(rng.uniform(*FURNITURE_FRICTION)), float(rng.uniform(*FURNITURE_BOUNCE)),
                      float(rng.uniform(*ROLLING)), float(rng.uniform(*SPINNING)), at)


def prop_pose(name, yaw, xy):
    return pose(Rotation.from_rotvec([0, 0, yaw]).as_matrix(), [*xy, LIFT - prop_points(name)[:, 2].min()])


def flat_turn(body, rng):
    points = np.concatenate(body.pieces)
    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2]
    thin = axes[2] if np.linalg.det(axes) > 0 else -axes[2]
    return Rotation.align_vectors([[0, 0, 1]], [thin])[0].as_matrix() if rng.random() < 0.7 else np.eye(3)


def resting_turn(body, rng):
    if rng.random() < 0.4:
        return Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
    return Rotation.from_rotvec([0, 0, rng.uniform(0, 2 * np.pi)]).as_matrix() @ flat_turn(body, rng)


def resting_pose(body, rng, xy, base=0.0):
    rotation = resting_turn(body, rng)
    lowest = (np.concatenate(body.pieces) @ rotation.T)[:, 2].min()
    return pose(rotation, [*xy, base + LIFT - lowest])


def on_top(world, i, top, rng):
    name, j = top
    p = world.bodies[j].pose
    points = prop_points(name)
    low, high = points.min(0)[:2] + 0.06, points.max(0)[:2] - 0.06
    local = rng.uniform(low, high)
    near = np.linalg.norm(points[:, :2] - local, axis=1) < 0.08
    if not near.any():
        raise NoPlace(f"no top under the drawn spot on {name}")
    height = points[near, 2].max()
    spot = p[:3, :3] @ np.r_[local, height] + p[:3, 3]
    return resting_pose(world.bodies[i], rng, spot[:2], spot[2])


def parked(i):
    return pose(np.eye(3), [PARKED + 3 * i, 0.0, 10.0])


def set_body(world, i, **values):
    bodies = list(world.bodies)
    bodies[i] = replace(bodies[i], **values)
    return replace(world, bodies=tuple(bodies))


def at_frame(world, play, f, which=None):
    out = world
    for i in range(len(world.bodies)) if which is None else which:
        out = set_body(out, i, pose=play.poses[f, i], centre_speed=play.centre_speeds[f, i], spin=play.spins[f, i],
                       acceleration=play.accelerations[f, i], spin_acceleration=play.spin_accelerations[f, i])
    return out


def joined(parts):
    return type(parts[0])(*(np.concatenate([getattr(p, field) for p in parts]) for field in parts[0].__dataclass_fields__))


def cut(play, frames):
    return type(play)(*(getattr(play, field)[:frames] for field in play.__dataclass_fields__))


def played(sim, world, kicks=(), first=0, last=PLAY):
    parts, now, start = [], world, first
    for f, i, speed, spin in sorted(k for k in kicks if first <= k[0] < last):
        if f > start:
            part = sim.play_motion(now, f - start + 1)
            parts.append(cut(part, f - start))
            now = at_frame(now, part, f - start)
        now = set_body(now, i, centre_speed=speed, spin=spin)
        start = f
    parts.append(sim.play_motion(now, last - start))
    return joined(parts)


def overlapping(sim, world, i):
    sim.play_motion(world, 1)
    m, d = sim.model, sim.data
    mj.mj_forward(m, d)
    return any(c.dist < 0 and i + 1 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) for c in d.contact[:d.ncon])


def free_place(sim, world, i, draw_pose, rng):
    for _ in range(TRIES):
        world = set_body(world, i, pose=draw_pose(rng))
        if not overlapping(sim, world, i):
            return world
    return None


class NoPlace(Exception):
    pass


class NoScene(Exception):
    pass


def placed(sim, world, i, draw_pose, rng):
    out = free_place(sim, world, i, draw_pose, rng)
    if out is None:
        raise NoPlace(f"no free place for body {i}")
    return out


def centre(body):
    return body.pose[:3, :3] @ body.centre_of_mass + body.pose[:3, 3]


def aimed(body, target, flight):
    return (target - centre(body)) / flight - GRAVITY * flight / 2


def looking(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward])


def min_jerk(share):
    share = np.clip(share, 0, 1)
    return share ** 3 * (10 - 15 * share + 6 * share ** 2)


def tum_track(path):
    a = np.loadtxt(path)
    keep = np.r_[True, np.diff(a[:, 0]) > 1e-4]
    return a[keep, 0] - a[0, 0], a[keep, 1:4], a[keep, 4:8]


def tum_window(rng, t, span):
    for _ in range(TRIES):
        start = rng.uniform(t[0] + 1.0, t[-1] - span - 1.0)
        inside = t[(t >= start - 1.0) & (t <= start + span + 1.0)]
        if np.diff(np.r_[start - 1.0, inside, start + span + 1.0]).max() <= TUM_GAP_S:
            return start
    return None


def real_shake(rng, times):
    for _ in range(TRIES):
        path = TUM[rng.integers(len(TUM))]
        t, p, q = tum_track(path)
        start = tum_window(rng, t, np.ptp(times))
        if start is not None:
            break
    else:
        raise RuntimeError("no TUM window without a gap")
    grid = np.arange(start - 1.0, start + np.ptp(times) + 1.0, 1 / TUM_RATE)
    q = q * np.sign(np.cumprod(np.r_[1.0, np.sign(np.einsum("ij,ij->i", q[1:], q[:-1]))]))[:, None]
    p, q = (np.stack([np.interp(grid, t, c) for c in x.T], 1) for x in (p, q))
    sigma = SHAKE_SMOOTH_S * TUM_RATE
    p_smooth, q_smooth = gaussian_filter1d(p, sigma, axis=0), gaussian_filter1d(q, sigma, axis=0)
    r, r_smooth = Rotation.from_quat(q), Rotation.from_quat(q_smooth)
    turn = (r_smooth.inv() * r).as_rotvec()
    move = np.einsum("nji,nj->ni", r_smooth.as_matrix(), p - p_smooth)
    at = start + times - times.min()
    turn, move = (np.stack([np.interp(at, grid, c) for c in x.T], 1) for x in (turn, move))
    return turn, move, dict(tum_file=path.name, tum_start_s=float(start), tum_span_s=float(np.ptp(times)))


def on_times(values, times):
    f = np.arange(len(values))
    flat = values.reshape(len(values), -1)
    return np.stack([np.interp(times, f, c) for c in flat.T], 1).reshape(len(times), *values.shape[1:])


def handheld(rng, stage, eye, aim, yaw_away=None, pitch_away=None):
    shutter = float(rng.uniform(*SHUTTER))
    offsets = np.linspace(-shutter / 2, shutter / 2, SUB_STEPS)
    times = np.clip((np.arange(PLAY)[:, None] + offsets).ravel(), 0, PLAY - 1)
    t = times / FPS
    velocity = on_times(np.gradient(eye[:, :2], axis=0) * FPS, times)
    speed = np.linalg.norm(velocity, axis=1)
    stride = np.clip(speed / STRIDE_SPEED, 0, 1)
    step_hz, phase = float(rng.uniform(*STEP_HZ)), float(rng.uniform(0, 2 * np.pi))
    side = np.c_[-velocity[:, 1], velocity[:, 0], np.zeros(len(t))] / np.maximum(speed, 1e-9)[:, None]
    eye = on_times(eye, times)
    eye[:, 2] += stride * STEP_BOB * np.cos(2 * np.pi * step_hz * t + phase)
    eye += side * (stride * STEP_SWAY * np.sin(np.pi * step_hz * t + phase))[:, None]
    look = on_times(aim, times) - eye
    yaw_away = np.zeros(len(t)) if yaw_away is None else on_times(yaw_away, times)
    pitch_away = np.zeros(len(t)) if pitch_away is None else on_times(pitch_away, times)
    below = float(rng.uniform(*OBJECTS_BELOW_CENTRE))
    heading = np.arctan2(look[:, 1], look[:, 0]) + yaw_away
    tilt = np.arctan2(look[:, 2], np.linalg.norm(look[:, :2], axis=1)) + np.radians(below * stage.fov) + pitch_away
    roll_deg = float(rng.uniform(*ROLL_DEG))
    forward = np.stack([np.cos(tilt) * np.cos(heading), np.cos(tilt) * np.sin(heading), np.sin(tilt)], 1)
    rot = np.stack([Rotation.from_rotvec([0, 0, np.radians(roll_deg)]).as_matrix() @ looking(e, e + d) for e, d in zip(eye, forward)])
    turn, move, source = real_shake(rng, t)
    on_frames = turn.reshape(PLAY, SUB_STEPS, 3)[:, SUB_STEPS // 2]
    step = (Rotation.from_rotvec(on_frames[:-1]).inv() * Rotation.from_rotvec(on_frames[1:])).magnitude()
    rms_step, rms_move = np.sqrt(np.mean(step ** 2)), np.sqrt(np.mean(move ** 2))
    if rms_step < 1e-5 or rms_move < 1e-6:
        raise RuntimeError(f"TUM window {source} barely moves: {rms_step:.2e} rad a frame, {rms_move:.2e} m")
    shake_deg_s = float(rng.uniform(*SHAKE_DEG_S))
    scale = np.radians(shake_deg_s / FPS) / rms_step
    move_scale = min(scale, SHAKE_MOVE_CAP / rms_move)
    shake = Rotation.from_rotvec(turn * scale).as_matrix()
    eye = eye + np.einsum("nji,nj->ni", rot, move * move_scale)
    rot = np.einsum("nji,njk->nik", shake, rot)
    sub = dict(eye_sub=eye.reshape(PLAY, SUB_STEPS, 3), rot_sub=rot.reshape(PLAY, SUB_STEPS, 3, 3), sub_offsets=offsets, shutter=shutter)
    record = dict(shutter_frames=shutter, step_hz=step_hz, step_phase=phase, objects_below_centre_share=below, roll_deg=roll_deg,
                  shake_deg_per_s=shake_deg_s, shake_scale=float(scale), shake_move_scale=float(move_scale), **source)
    return eye.reshape(PLAY, SUB_STEPS, 3)[:, SUB_STEPS // 2], rot.reshape(PLAY, SUB_STEPS, 3, 3)[:, SUB_STEPS // 2], sub, record


def walked_share(rng, record):
    f = np.arange(PLAY)
    if rng.random() < STANDING_SHARE:
        record.update(walk="standing")
        return np.zeros(PLAY), 0.0
    speeds, starts, spans = (BRISK_SPEED, BRISK_START_S, BRISK_S) if record["brisk"] else (WALK_SPEED, WALK_START_S, WALK_S)
    speed, start, span = float(rng.uniform(*speeds)), float(rng.uniform(*starts)), float(rng.uniform(*spans))
    record.update(walk_speed_m_s=speed, walk_start_s=start, walk_s=span)
    return min_jerk((seconds(f) - start) / span), speed * span


def arc_path(rng, azimuth, reach, height, share, length, record):
    direction, drift = int(rng.choice([-1, 1])), float(rng.uniform(-0.15, 0.15))
    if record["brisk"]:
        drift = float(np.clip(rng.uniform(*BRISK_REACH) - reach, -length, length))
        length = np.sqrt(length ** 2 - drift ** 2)
    record.update(walk_direction=direction, reach_drift_m=drift)
    a = azimuth + direction * length / reach * share
    r = reach + drift * share
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(PLAY, height)], 1)


def stand_spot(rng, stage, reach, height, around=None, spread=None):
    for _ in range(TRIES):
        azimuth = rng.uniform(0, 2 * np.pi) if around is None else around + rng.uniform(-spread, spread)
        eye = np.array([reach * np.cos(azimuth), reach * np.sin(azimuth), height])
        if stage.free_at(eye[None, :2]).min() > STAND_CLEAR:
            return azimuth
    return None


def gaze_points(rng, at, wander, record):
    first = at + np.r_[rng.uniform(-wander, wander, 2), rng.uniform(0.0, 0.1)]
    last = at + np.r_[rng.uniform(-wander, wander, 2), rng.uniform(0.0, 0.1)]
    record.update(gaze_start=first.tolist(), gaze_end=last.tolist())
    share = min_jerk(np.arange(PLAY) / (PLAY - 1))[:, None]
    return (1 - share) * first + share * last


def walking_camera(rng, stage, record):
    reach, height = float(rng.uniform(*REACH)), float(rng.uniform(*EYE_HEIGHT))
    azimuth = stand_spot(rng, stage, reach, height)
    if azimuth is None:
        return None
    record.update(brisk=bool(rng.random() < BRISK_SHARE))
    share, length = walked_share(rng, record)
    eye = arc_path(rng, azimuth, reach, height, share, length, record)
    if stage.free_at(eye[:, :2]).min() <= STAND_CLEAR:
        return None
    record.update(reach_m=reach, height_m=height, azimuth=float(azimuth))
    return eye


def look_away(rng, record, start_s, turn_s, hold_s, yaw_deg, lift_deg, end_s=None, fastest=FASTEST_TURN):
    yaw, lift = float(rng.choice([-1, 1]) * rng.uniform(*yaw_deg)), float(rng.uniform(*lift_deg))
    slowest = 1.875 * abs(yaw) / fastest
    out_s, hold, back_s = max(slowest, float(rng.uniform(*turn_s))), float(rng.uniform(*hold_s)), max(slowest, float(rng.uniform(*turn_s)))
    a = float(rng.uniform(*start_s)) if end_s is None else float(rng.uniform(0, max(0, end_s - out_s - hold - back_s)))
    b, c, e = a + out_s, a + out_s + hold, a + out_s + hold + back_s
    t = seconds(np.arange(PLAY))
    back = float(rng.uniform(*BACK_SHORT))
    away = min_jerk((t - a) / (b - a)) - back * min_jerk((t - c) / (e - c))
    record.update(look_away=dict(out_start_s=a, out_end_s=b, back_start_s=c, back_end_s=e, yaw_deg=yaw, lift_deg=lift, back_share=back))
    return np.radians(yaw) * away, np.radians(lift) * away


def movi_camera(rng, stage, record):
    eye = walking_camera(rng, stage, record)
    if eye is None:
        return None
    look = str(rng.choice(["early", "far", "late"], p=[EARLY_SHARE, FAR_SHARE, 1 - EARLY_SHARE - FAR_SHARE]))
    record.update(look=look)
    if look == "early":
        yaw, lift = look_away(rng, record, None, EARLY_TURN_S, EARLY_HOLD_S, np.array(EARLY_VIEWS) * stage.fov, GLANCE_LIFT, EARLY_END_S, FASTEST_LOOK_VIEWS * stage.fov)
    elif look == "far":
        yaw, lift = look_away(rng, record, FAR_START_S, TURN_S, HOLD_S, np.array(FAR_VIEWS) * stage.fov, GLANCE_LIFT, fastest=FASTEST_LOOK_VIEWS * stage.fov)
    else:
        yaw, lift = look_away(rng, record, GLANCE_START_S, GLANCE_TURN_S, GLANCE_HOLD_S, GLANCE_TURN, GLANCE_LIFT)
    camera = handheld(rng, stage, eye, gaze_points(rng, np.zeros(3), 0.15, record), yaw, lift)
    turned = Rotation.from_matrix(camera[1][:frame(EARLY_END_S)])
    fastest = np.degrees((turned[1:] * turned[:-1].inv()).magnitude().max()) * FPS
    return camera if fastest <= FASTEST_VIEWS * stage.fov else None


def turned_away(rng, stage, record):
    eye = walking_camera(rng, stage, record)
    if eye is None:
        return None
    yaw, lift = look_away(rng, record, AWAY_START_S, TURN_S, HOLD_S, AWAY_TURN, AWAY_LIFT)
    return handheld(rng, stage, eye, gaze_points(rng, np.zeros(3), 0.1, record), yaw, lift)


def behind_wall(rng, stage, record):
    for _ in range(TRIES):
        side = float(rng.uniform(0, 2 * np.pi))
        reach, height = float(rng.uniform(*WALL_REACH)), float(rng.uniform(*CROUCH_HEIGHT))
        start = float(side + rng.choice([-1, 1]) * np.radians(rng.uniform(*SIDE_TURN)))
        walk_s = float(rng.uniform(*WALK_IN_S))
        end = float(side + np.radians(rng.uniform(-5, 5)))
        a = start + (end - start) * min_jerk(seconds(np.arange(PLAY)) / walk_s)
        eye = np.stack([reach * np.cos(a), reach * np.sin(a), np.full(PLAY, height)], 1)
        if stage.free_at(eye[:, :2]).min() > STAND_CLEAR:
            break
    else:
        return None
    behind = float(rng.uniform(0.1, 0.3))
    record.update(reach_m=reach, height_m=height, walk_in_s=walk_s, side=side, start_azimuth=start, end_azimuth=end, gaze_behind_wall_m=behind)
    out, across = np.array([np.cos(side), np.sin(side), 0.0]), np.array([-np.sin(side), np.cos(side), 0.0])
    eye, rot, sub, shake = handheld(rng, stage, eye, gaze_points(rng, np.array([0, 0, 0.05]) - behind * out, 0.08, record))
    return eye, rot, sub, shake, out, across, side


def in_view(points, eye, rot, fov):
    cam = (points - eye) @ rot.T
    half = np.tan(np.radians(fov / 2))
    return (cam[:, 2] > 0) & (np.abs(cam[:, :2]) < half * np.maximum(cam[:, 2:], 1e-9)).all(1)


def corners_of(body, most=64):
    points = np.concatenate(body.pieces)
    return points[::max(1, len(points) // most)]


def set_state(sim, poses):
    m, d = sim.model, sim.data
    for i, p in enumerate(poses):
        q = m.jnt_qposadr[i]
        d.qpos[q:q + 3] = p[:3, 3]
        d.qpos[q + 3:q + 7] = np.roll(Rotation.from_matrix(p[:3, :3]).as_quat(), 1)
    mj.mj_forward(m, d)


def seen_now(sim, i, corners, p, eye, rot, fov):
    world_corners = corners @ p[:3, :3].T + p[:3, 3]
    geom = np.zeros(1, np.int32)
    for corner in world_corners[in_view(world_corners, eye, rot, fov)]:
        ray = corner - eye
        reach = np.linalg.norm(ray)
        hit = mj.mj_ray(sim.model, sim.data, eye, ray / reach, None, 1, i + 1, geom)
        if hit < 0 or hit > reach - 1e-3:
            return True
    return False


def seen_table(sim, world, poses, eye, rot, fov, which):
    corners = {i: corners_of(world.bodies[i]) for i in which}
    out = np.zeros((len(poses), len(which)), bool)
    for f in range(len(poses)):
        set_state(sim, poses[f])
        for k, i in enumerate(which):
            out[f, k] = seen_now(sim, i, corners[i], poses[f, i], eye[f], rot[f], fov)
    return out


def hidden(sim, world, i, eye, rot, fov):
    set_state(sim, np.stack([b.pose for b in world.bodies]))
    return not seen_now(sim, i, corners_of(world.bodies[i]), world.bodies[i].pose, eye, rot, fov)


def surface_speed(world, play):
    reach = np.array([np.linalg.norm(np.concatenate(b.pieces) - b.centre_of_mass, axis=1).max() for b in world.bodies])
    return np.linalg.norm(play.centre_speeds, axis=-1) + np.linalg.norm(play.spins, axis=-1) * reach


def contact_pairs(sim, poses):
    set_state(sim, poses)
    m, d = sim.model, sim.data
    return {tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))) for c in d.contact[:d.ncon] if c.dist < 2e-3}


def new_contacts_after_render(sim, world, play):
    speed = surface_speed(world, play)
    late = []
    for f in range(RENDER, PLAY):
        for i in np.flatnonzero(play.touching[f] & ~play.touching[f - 1]):
            late.append((seconds(f), "lands", int(i)))
    still = speed[:RENDER].max(0) < CONTACT_SPEED
    for i in np.flatnonzero(still & (speed[RENDER:].max(0) >= CONTACT_SPEED)):
        late.append((seconds(RENDER + int(np.argmax(speed[RENDER:, i] >= CONTACT_SPEED))), "still through the render, moves after", int(i)))
    pairs = contact_pairs(sim, play.poses[RENDER - 1])
    for f in range(RENDER, PLAY):
        now = contact_pairs(sim, play.poses[f])
        for a, b in now - pairs:
            if max(speed[f, a - 1] if a else 0.0, speed[f, b - 1]) > CONTACT_SPEED:
                late.append((seconds(f), "pair meets", a - 1, b - 1))
        pairs = now
    return late


def spans(mask):
    out, start = [], None
    for f, on in enumerate(list(mask) + [False]):
        if on and start is None:
            start = f
        if not on and start is not None:
            out.append((start, f))
            start = None
    return out


def left_and_came_back(sim, world, play, eye, rot, fov, scanned):
    moved = np.linalg.norm(play.poses[:RENDER, :, :3, 3] - play.poses[:1, :, :3, 3], axis=-1).max(0) > STATIC_M
    which = [i for i in scanned if moved[i]]
    if not which:
        return []
    seen = seen_table(sim, world, play.poses[:RENDER], eye, rot, fov, which)
    speed = surface_speed(world, play)[:RENDER]
    found = []
    for k, i in enumerate(which):
        for a, b in spans(~seen[:, k]):
            if a > 0 and b < RENDER and b - a >= LEAVE_VIEW_S * FPS and speed[a:b, i].max() > CONTACT_SPEED:
                found.append(dict(body=int(i), out_s=seconds(a), back_s=seconds(b)))
    return found


def clear_of_room(play, world, stage):
    corners = np.concatenate([np.einsum("nij,kj->nki", play.poses[:, i, :3, :3], corners_of(b)) + play.poses[:, i, None, :3, 3]
                              for i, b in enumerate(world.bodies)], 1).reshape(-1, 3)
    return stage.free_at(corners[:, :2]).min() > BODY_CLEAR and corners[:, 2].max() < CEILING_CLEAR


def furniture_moved(play, props):
    if not props:
        return 0.0
    return float(np.linalg.norm(play.poses[:, props, :3, 3] - play.poses[:1, props, :3, 3], axis=-1).max())


def hit_frame(play, target):
    path = np.linalg.norm(play.poses[:, target, :3, 3] - play.poses[0, target, :3, 3], axis=-1)
    return int(np.argmax(path > 0.005)) if path.max() > HIT_MOVE else None


def scene_bodies(rng, catalog, home, count, props):
    picked = rng.choice(len(catalog), count, replace=False)
    made = [scanned_body(*catalog[k], home, rng, parked(i)) for i, k in enumerate(picked)]
    bodies = [b for b, _ in made] + [prop_body(n, rng, parked(count + j)) for j, n in enumerate(props)]
    return bodies, [catalog[k][0] for k in picked] + list(props), [catalog[k][1] for k in picked] + ["furniture"] * len(props), [m for _, m in made]


def new_world(rng, bodies):
    return World(tuple(bodies), float(rng.uniform(*FLOOR_FRICTION)), FLOOR_BOUNCE, float(rng.uniform(*ROLLING)),
                 float(rng.uniform(*SPINNING)), GRAVITY, FPS)


def settled(sim, world, resting):
    play = sim.play_motion(world, SETTLE)
    return at_frame(world, play, SETTLE - 1, resting)


def thrown_spin(rng, most):
    axis = rng.normal(size=3)
    return axis / np.linalg.norm(axis) * rng.uniform(0, most)


def long_side_yaw(name):
    extent = np.ptp(prop_points(name), 0)
    return 0.0 if extent[0] >= extent[1] else np.pi / 2


def place_scenery(sim, world, rng, stage, eye, props, first):
    away = np.arctan2(eye[:, 1], eye[:, 0])
    for j, name in enumerate(props):
        i = first + j
        if i == stage.wall:
            continue
        tall = np.ptp(prop_points(name)[:, 2]) > TALL

        def draw_pose(r):
            for _ in range(TRIES):
                azimuth = r.uniform(0, 2 * np.pi)
                if np.abs(np.angle(np.exp(1j * (away + np.pi - azimuth)))).max() > np.radians(BACKDROP_SPREAD / 2 if tall else BACKDROP_SPREAD):
                    continue
                xy = r.uniform(*(TALL_REACH if tall else SCENERY_REACH)) * np.array([np.cos(azimuth), np.sin(azimuth)])
                p = prop_pose(name, azimuth - np.pi / 2 + long_side_yaw(name) + r.uniform(-0.3, 0.3), xy)
                hull = prop_points(name) @ p[:3, :3].T + p[:3, 3]
                if stage.free_at(hull[:, :2]).min() > BODY_CLEAR and Delaunay(hull[:, :2]).find_simplex(eye[:, :2]).max() < 0 \
                        and np.linalg.norm(eye[:, None, :2] - hull[None, ::8, :2], axis=-1).min() > 0.3:
                    return p
            raise NoPlace(f"no backdrop place for {name}")
        world = placed(sim, world, i, draw_pose, rng)
    return world


def resting_on(world, i, props, names):
    points = corners_of(world.bodies[i]) @ world.bodies[i].pose[:3, :3].T + world.bodies[i].pose[:3, 3]
    if points[:, 2].min() < 0.02:
        return None
    for j in props:
        hull = prop_points(names[j]) @ world.bodies[j].pose[:3, :3].T + world.bodies[j].pose[:3, 3]
        if Delaunay(hull[:, :2]).find_simplex(points[:, :2].mean(0)) >= 0:
            return names[j]
    return "another object"


def place_stills(sim, world, rng, stage, stills, props, first):
    tops = [(n, first + j) for j, n in enumerate(props) if FURNITURE[n]["flat_top"]]
    for i in stills:
        if tops and rng.random() < ON_TOP_SHARE:
            top = tops[rng.integers(len(tops))]
            world = placed(sim, world, i, lambda r: on_top(world, i, top, r), rng)
        else:
            world = placed(sim, world, i, lambda r: resting_pose(world.bodies[i], r, r.uniform(-stage.spread, stage.spread, 2)), rng)
    return world


def slide_speed(body, floor_friction, start, goal, arrive, rng):
    gap = goal[:2] - start[:2]
    reach = np.linalg.norm(gap)
    slow = pair(body.friction, floor_friction) * 9.81
    arrive = min(arrive, np.sqrt(2 * reach / slow))
    push, hop = float(rng.uniform(0.9, 1.3)), float(rng.uniform(0.0, 0.4))
    speed = (reach / arrive + slow * arrive / 2) * push
    return np.r_[gap / reach * speed, hop], dict(goal=np.asarray(goal).tolist(), arrive_s=float(arrive), push_factor=push, hop_m_s=hop)


def by_the_feet(sim, world, i, rng, stage, eye, rot, until, toss=False):
    forward = rot[until, 2, :2] / np.linalg.norm(rot[until, 2, :2])
    right = rot[until, 0, :2] / np.linalg.norm(rot[until, 0, :2])

    def draw_pose(r):
        for _ in range(TRIES):
            p = resting_pose(world.bodies[i], r, eye[until, :2] + forward * r.uniform(0.05, 0.4) + right * r.uniform(-0.5, 0.5))
            if toss:
                p[2, 3] += r.uniform(0.3, 0.8)
            corners = corners_of(world.bodies[i]) @ p[:3, :3].T + p[:3, 3]
            if stage.free_at(corners[:, :2]).min() > BODY_CLEAR and not any(in_view(corners, eye[g], rot[g], stage.fov).any() for g in range(until + 2)):
                return p
        raise NoPlace(f"no place out of view by the feet for body {i}")
    return placed(sim, world, i, draw_pose, rng)


def launch(rng, body, floor_friction, toss):
    goal = np.r_[rng.uniform(-0.35, 0.35, 2), 0.05]
    if toss:
        flight = float(rng.uniform(0.45, 0.8))
        return aimed(body, goal, flight), thrown_spin(rng, 15), dict(toss=True, goal=goal.tolist(), flight_s=flight)
    arrive = float(rng.uniform(0.5, 1.0))
    speed, record = slide_speed(body, floor_friction, centre(body), goal, arrive, rng)
    return speed, thrown_spin(rng, 8), dict(toss=False, **record)


def quiet_frame(world, play, skip):
    speed = surface_speed(world, play)
    others = [i for i in range(len(world.bodies)) if i not in skip]
    for f in range(frame(SECOND_EVENT_S[0]), frame(SECOND_EVENT_S[1]) + 1):
        if speed[f, others].max() < QUIET_SPEED:
            return f
    return None


class Scene:
    def __init__(self, rng, kind, split, catalog, skies, home, fov):
        self.rng, self.kind, self.split, self.catalog, self.home = rng, kind, split, catalog, home
        rooms = [n for n, r in ROOMS.items() if r["split"] == split]
        if not rooms:
            raise SystemExit(f"no room in the {split} split")
        self.stage = Stage(rooms[rng.integers(len(rooms))], rng, skies, fov)
        self.camera = dict()
        self.events = []
        self.roles = {}
        self.on = {}
        self.reasons = []
        self.launches = {}

    def no(self, reason):
        self.reasons.append(reason)

    def log(self, t, event, body=None, **more):
        self.events.append(dict(t_s=round(float(t), 4), event=event, **({} if body is None else dict(body=int(body), name=self.names[body])), **more))

    def furniture_pool(self, use=None):
        return [n for n, f in FURNITURE.items() if f["split"] == self.split and (use is None or f["use"] == use)]

    def furniture_pick(self, pool, count):
        return [str(n) for n in self.rng.choice(pool, count, replace=False)]

    def bodies(self, count, props):
        bodies, self.names, self.categories, self.mass_draws = scene_bodies(self.rng, self.catalog, self.home, count, props)
        world = new_world(self.rng, bodies)
        self.props = list(range(count, len(bodies)))
        return world, Simulator(world)

    def movi(self):
        rng, stage = self.rng, self.stage
        made = movi_camera(rng, stage, self.camera)
        if made is None:
            return self.no("camera")
        self.eye, self.rot, self.sub, shake = made
        self.camera.update(shake)
        still, thrown = int(rng.integers(4, 9)), int(rng.integers(2, 5))
        props = self.furniture_pick(self.furniture_pool(), int(rng.integers(*SCENERY_COUNT)))
        kicker = still + thrown
        world, sim = self.bodies(kicker + 1, props)
        world = place_scenery(sim, world, rng, stage, self.eye, props, kicker + 1)
        if world is None:
            return self.no("scenery")
        world = place_stills(sim, world, rng, stage, range(still), props, kicker + 1)
        world = by_the_feet(sim, world, kicker, rng, stage, self.eye, self.rot, frame(SECOND_EVENT_S[1]))
        if world is None:
            return self.no("kicker place")
        world = settled(sim, world, list(range(still)) + [kicker] + self.props)
        self.on = {i: resting_on(world, i, self.props, self.names) for i in range(still)}
        for i in range(still, kicker):
            toss = rng.random() < TOSS_SHARE
            world = by_the_feet(sim, world, i, rng, stage, self.eye, self.rot, 0, toss)
            if world is None:
                return self.no("thrown place")
            speed, spin, self.launches[i] = launch(rng, world.bodies[i], world.floor_friction, toss)
            world = set_body(world, i, centre_speed=speed, spin=spin)
            self.roles[i] = "tossed" if toss else "slid"
        self.roles.update({i: "resting" for i in range(still)})
        return self.finish(sim, world, kicker, dict(target=-1, hit=-1, wall=-1, miss=False))

    def hit(self):
        rng, stage = self.rng, self.stage
        wall = self.kind == "hit_hidden"
        made = behind_wall(rng, stage, self.camera) if wall else turned_away(rng, stage, self.camera)
        if made is None:
            return self.no("camera")
        self.eye, self.rot, self.sub, shake = made[:4]
        self.camera.update(shake)
        still = int(rng.integers(3, 7))
        occluder = self.furniture_pick(self.furniture_pool("occluder"), 1) if wall else []
        extra = [n for n in self.furniture_pick(self.furniture_pool(), int(rng.integers(*((0, 2) if wall else (1, 3))))) if n not in occluder]
        props = occluder + extra
        target, thrower, kicker, first = int(rng.integers(still)), still, still + 1, still + 2
        world, sim = self.bodies(first, props)
        miss = bool(rng.random() < MISS_SHARE)
        if wall:
            out, across, side = made[4:]
            stage.wall, name = first, occluder[0]
            world = placed(sim, world, first, lambda r: prop_pose(name, side + np.pi / 2 + long_side_yaw(name), [0.0, 0.0]), rng)
            depth = np.ptp(prop_points(name), 0)[:2].min() / 2
            length = np.ptp(prop_points(name), 0)[:2].max() / 2
            world = placed(sim, world, target, lambda r: resting_pose(world.bodies[target], r, (-(depth + r.uniform(0.04, 0.15)) * out + r.uniform(-0.6, 0.6) * length * across)[:2]), rng)
        else:
            world = placed(sim, world, target, lambda r: resting_pose(world.bodies[target], r, r.uniform(-0.3, 0.3, 2)), rng)
        world = place_scenery(sim, world, rng, stage, self.eye, props, first)
        if world is None:
            return self.no("scenery")
        world = place_stills(sim, world, rng, stage, [i for i in range(still) if i != target], props, first)
        world = by_the_feet(sim, world, kicker, rng, stage, self.eye, self.rot, frame(SECOND_EVENT_S[1]))
        if world is None:
            return self.no("kicker place")
        world = settled(sim, world, list(range(still)) + [kicker] + self.props)
        self.on = {i: resting_on(world, i, self.props, self.names) for i in range(still)}
        span = max(1, frame(HIT_SPAN_S))
        early = frame(HIT_LATEST_S) + span + 1
        hid = np.array([hidden(sim, world, target, self.eye[g], self.rot[g], stage.fov) for g in range(early)])
        window = [g for g in range(max(frame(HIT_EARLIEST_S), span), frame(HIT_LATEST_S) + 1) if hid[g - span:g + span + 1].all()] if not hid[0] else []
        if not window:
            return self.no("no hidden window")
        goal = centre(world.bodies[target])
        self.roles.update({i: "resting" for i in range(still)})
        self.roles.update({target: "target", thrower: "pushed"})
        for _ in range(THROWS):
            if wall:
                start = lambda r: resting_pose(world.bodies[thrower], r, (goal + r.uniform(-0.1, 0.1) * out + r.choice([-1, 1]) * r.uniform(length + 0.15, length + 0.45) * across)[:2])
            else:
                heading = rng.uniform(0, 2 * np.pi)
                start = lambda r: resting_pose(world.bodies[thrower], r, goal[:2] + r.uniform(0.3, 0.6) * np.array([np.cos(heading), np.sin(heading)]))
            try_world = free_place(sim, world, thrower, start, rng)
            if try_world is None:
                continue
            arrive = (rng.choice(window) + rng.uniform(-0.5, 0.5)) / FPS
            body = try_world.bodies[thrower]
            speed, self.launches[thrower] = slide_speed(body, try_world.floor_friction, centre(body), goal, arrive, rng)
            try_world = set_body(try_world, thrower, centre_speed=speed, spin=thrown_spin(rng, 5))
            play = played(sim, try_world, last=early + frame(0.5))
            if furniture_moved(play, self.props) > FURNITURE_STILL:
                self.no("throw: furniture moved")
                continue
            seen_start = seen_table(sim, try_world, play.poses[:frame(SEEN_THROW_S) + 1], self.eye, self.rot, stage.fov, [thrower])
            if not seen_start.all():
                self.no("throw: pushed body not seen at the start")
                continue
            f = hit_frame(play, target)
            if miss != (f is None) or (f is not None and (f < 2 or not all(hidden(sim, at_frame(try_world, play, g), target, self.eye[g], self.rot[g], stage.fov)
                                                                         for g in range(max(f - span, 0), f + span + 1)))):
                self.no("throw: hit or miss not as planned")
                continue
            done = self.finish(sim, try_world, kicker, dict(target=target, hit=-1 if f is None else f, wall=first if wall else -1, miss=miss))
            if done is not None:
                return done
        return self.no("no throw")

    def finish(self, sim, world, kicker, plan):
        rng, stage = self.rng, self.stage
        first_play = played(sim, world, last=frame(SECOND_EVENT_S[1]) + 1)
        f2 = quiet_frame(world, first_play, set(self.props))
        if f2 is None:
            return self.no("not quiet")
        later = min(f2 + int(rng.integers(0, frame(0.3) + 1)), frame(SECOND_EVENT_S[1]))
        others = [i for i in range(len(world.bodies)) if i not in self.props]
        if surface_speed(world, first_play)[later, others].max() < QUIET_SPEED:
            f2 = later
        toss = rng.random() < TOSS_SHARE
        speed, spin, self.launches[kicker] = launch(rng, at_frame(world, first_play, f2).bodies[kicker], world.floor_friction, toss)
        kicks = [(f2, kicker, speed, spin)]
        play = played(sim, world, kicks)
        moved = furniture_moved(play, self.props)
        if moved > FURNITURE_STILL:
            return self.no(f"furniture moved {'over 1 cm' if moved > 0.01 else 'over 1 mm' if moved > 0.001 else 'under 1 mm'}")
        if not clear_of_room(play, world, stage):
            return self.no("left the free floor")
        if plan["target"] >= 0 and hit_frame(play, plan["target"]) != (None if plan["miss"] else plan["hit"]):
            return self.no("planned hit changed")
        late = new_contacts_after_render(sim, world, play)
        if late:
            return self.no("new contact after the render")
        scanned = [i for i in range(len(world.bodies)) if i not in self.props]
        back = left_and_came_back(sim, world, play, self.eye, self.rot, stage.fov, scanned)
        if not back:
            return self.no("nothing left and came back")
        self.roles[kicker] = "kicked, tossed" if toss else "kicked, slid"
        for i, role in self.roles.items():
            if role in ("tossed", "slid", "pushed"):
                self.log(0.0, role, i)
        self.log(seconds(f2), "kick, toss" if toss else "kick, slide", kicker)
        if plan["target"] >= 0:
            self.log(seconds(plan["hit"]) if plan["hit"] >= 0 else PLAY_S, "planned miss" if plan["miss"] else "hit while hidden", plan["target"])
        for name, value in self.camera.get("look_away", {}).items():
            if name.endswith("_s"):
                self.log(value, f"camera look-away {name[:-2].replace('_', ' ')}")
        if "walk_start_s" in self.camera:
            self.log(self.camera["walk_start_s"], "camera starts walking")
            self.log(self.camera["walk_start_s"] + self.camera["walk_s"], "camera stops walking")
        for b in back:
            self.log(b["out_s"], "leaves view", b["body"])
            self.log(b["back_s"], "back in view", b["body"])
        self.events.sort(key=lambda e: e["t_s"])
        self.checks = dict(furniture_moved_mm=1000 * moved, late_new_contacts=len(late), left_and_came_back=len(back), second_event_s=seconds(f2))
        self.plan, self.kicks, self.kicker = plan, kicks, kicker
        return world, sim, play


def made_scene(index, split, catalog, skies, home, fov):
    kind = KINDS[index % len(KINDS)]
    rng = np.random.default_rng([index, 7])
    reasons = {}
    for attempt in range(SCENE_TRIES):
        scene = Scene(rng, kind, split, catalog, skies, home, fov)
        try:
            made = scene.movi() if kind == "movi" else scene.hit()
        except NoPlace:
            made = scene.no("no free place")
        if made is not None:
            return scene, attempt, made
        for reason in scene.reasons:
            reasons[reason] = reasons.get(reason, 0) + 1
    raise NoScene(kind, reasons)


def restart_gap_mm(sim, world, play, kicks):
    again = played(sim, at_frame(world, play, RESTART), kicks, first=RESTART)
    gap = np.linalg.norm(again.poses[:, :, :3, 3] - play.poses[RESTART:, :, :3, 3], axis=-1)
    return 1000 * float(gap[1].max()), 1000 * float(gap[-1].max())


def exposure_frame(world, play, eye, rot, fov, scanned):
    counts = [in_view(np.stack([play.poses[f, i, :3, :3] @ world.bodies[i].centre_of_mass + play.poses[f, i, :3, 3] for i in scanned]), eye[f], rot[f], fov).sum()
              for f in range(RENDER)]
    return int(np.argmax(counts))


def pitch_down_deg(rot):
    return -np.degrees(np.arcsin(np.clip(rot[:, 2, 2], -1, 1)))


def body_record(world, i, name, category, role, on, mass_draw, launch_record):
    b = world.bodies[i]
    return dict(index=i, name=name, category=category, role=role, on_furniture=on, mass_draw=mass_draw, launch=launch_record, mass_kg=b.mass, friction=b.friction, bounce=b.bounce, rolling_m=b.rolling,
                spinning_m=b.spinning, centre_of_mass=b.centre_of_mass.tolist(), inertia_about_centre=b.inertia_about_centre.tolist(), start_pose=b.pose.tolist(),
                start_speed=b.centre_speed.tolist(), start_spin=b.spin.tolist())


def write_clip(index, split, catalog, skies, home, out, rendered, fov):
    started = time.time()
    scene, attempt, (world, sim, play) = made_scene(index, split, catalog, skies, home, fov)
    stage = scene.stage
    name = f"mj{index:06d}"
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    props = scene.props
    scanned = [i for i in range(len(world.bodies)) if i not in props]
    pitch = pitch_down_deg(scene.rot)
    exposure = min(exposure_frame(world, play, scene.eye, scene.rot, stage.fov, scanned), rendered - 1)
    moved = np.linalg.norm(play.poses[:, :, :3, 3] - play.poses[:1, :, :3, 3], axis=-1).max(0)
    np.savez(folder / "bodies.npz", kind=scene.kind, names=np.array(scene.names), categories=np.array(scene.categories),
             render_segment=np.array([scanned.index(i) + 1 if i in scanned else 0 for i in range(len(world.bodies))]),
             static=moved < STATIC_M, mass=[b.mass for b in world.bodies], inertia_about_centre=np.stack([b.inertia_about_centre for b in world.bodies]),
             centre_of_mass=np.stack([b.centre_of_mass for b in world.bodies]), friction=[b.friction for b in world.bodies], bounce=[b.bounce for b in world.bodies],
             rolling=[b.rolling for b in world.bodies], spinning=[b.spinning for b in world.bodies],
             floor_friction=world.floor_friction, floor_bounce=world.floor_bounce, floor_rolling=world.floor_rolling, floor_spinning=world.floor_spinning,
             gravity=world.gravity, fps=world.fps, rendered_frames=rendered, pose=play.poses, centre_speed=play.centre_speeds, spin=play.spins,
             acceleration=play.accelerations, spin_acceleration=play.spin_accelerations, touching=play.touching, target=scene.plan["target"],
             hit_frame=scene.plan["hit"], wall=scene.plan["wall"], props=np.array(props, int), kicker=scene.kicker,
             kicks=np.array([[f, i, *speed, *spin] for f, i, speed, spin in scene.kicks]))
    next_mm, end_mm = restart_gap_mm(sim, world, play, scene.kicks)
    manifest = dict(clip=name, seed=index, split=split, kind=scene.kind, scene_tries=attempt + 1, fps=FPS, played_s=PLAY_S, rendered_s=rendered / FPS,
                    played_frames=PLAY, rendered_frames=rendered, engine_step_hz=FPS * sim.substeps, stage=stage.record(), camera=scene.camera,
                    camera_after_render="continues its planned path (walk, gaze drift, hand shake) to the end of the play",
                    camera_pitch_down_deg=[float(pitch.min()), float(np.median(pitch)), float(pitch.max())], exposure_frame=exposure,
                    floor=dict(friction=world.floor_friction, bounce=world.floor_bounce, rolling_m=world.floor_rolling, spinning_m=world.floor_spinning),
                    bodies=[body_record(world, i, scene.names[i], scene.categories[i], "furniture" if i in props else scene.roles[i], scene.on.get(i),
                                        scene.mass_draws[i] if i not in props else None, scene.launches.get(i))
                            for i in range(len(world.bodies))],
                    kicks=[dict(t_s=seconds(f), body=int(i), speed=np.asarray(speed).tolist(), spin=np.asarray(spin).tolist()) for f, i, speed, spin in scene.kicks],
                    events=scene.events, checks=dict(**scene.checks, restart_gap_next_frame_mm=next_mm, restart_gap_end_mm=end_mm))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    np.savez(folder / "scene.npz", names=np.array([scene.names[i] for i in scanned]), poses=play.poses[:, scanned], eye=scene.eye, rot=scene.rot, fov=stage.fov, seed=index,
             fps=FPS, rendered_frames=rendered, props=np.array([scene.names[i] for i in props]), prop_poses=play.poses[:, props], room=stage.name,
             room_blend=stage.room["blend"], sun=str(stage.room["sun"]), fill=str(stage.room["fill"]), room_centre=stage.centre, floor_z=stage.floor_z,
             light=np.array([stage.light[k] for k in ("sun_turn_deg", "sun_tilt_deg", "sun_scale", "fill_scale")]), sky=stage.sky, sky_turn_deg=stage.light["sky_turn_deg"],
             exposure_frame=exposure, **scene.sub)
    print(f"{name} {scene.kind} in {stage.name} under {stage.sky}: {len(world.bodies)} bodies ({len(props)} furniture), {int((moved >= STATIC_M).sum())} moving, tries {attempt + 1}, "
          f"fov {stage.fov:.0f}, pitch down {pitch.min():.0f}-{pitch.max():.0f} deg, second event at {scene.checks['second_event_s']:.2f} s, "
          f"{scene.checks['left_and_came_back']} leave-and-return, restart gap {next_mm:.2g}/{end_mm:.2g} mm, {time.time() - started:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, nargs="+", default=[])
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--fetch-all", action="store_true")
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    p.add_argument("--skies-in")
    p.add_argument("--fov", type=float, nargs=2, default=FOV, help="the narrowest and widest lens, degrees")
    p.add_argument("--longest", type=float, nargs=2, default=LONGEST, help="the shortest and longest objects used, metres")
    p.add_argument("--rendered", type=int, default=RENDER, help="how many frames to render")
    args = p.parse_args()
    home, out = Path(args.home), Path(args.out)
    home.mkdir(parents=True, exist_ok=True)
    catalog, skies = catalog_of(home, args.split, args.longest), skies_of(home, args.split)
    if args.skies_in:
        skies = [sky for sky in skies if (Path(args.skies_in) / f"{sky[0]}.tar.gz").exists()]
        if not skies:
            raise SystemExit(f"no {args.split} sky in {args.skies_in}")
        print(f"skies on hand: {[name for name, _ in skies]}", flush=True)
    if args.fetch_all:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda entry: fetch(entry[0], home), catalog))
        print(f"{len(catalog)} {args.split} objects in {home}", flush=True)
    for index in args.clips:
        try:
            write_clip(index, args.split, catalog, skies, home, out, args.rendered, args.fov)
        except NoScene as failed:
            kind, reasons = failed.args
            skipped = out / "skipped"
            skipped.mkdir(parents=True, exist_ok=True)
            (skipped / f"mj{index:06d}.json").write_text(json.dumps(dict(index=index, split=args.split, kind=kind, tries=SCENE_TRIES, reasons=reasons)))
            print(f"SKIPPED clip {index}: no {kind} scene in {SCENE_TRIES} tries; failed at (line: count) {reasons}", flush=True)


if __name__ == "__main__":
    main()
