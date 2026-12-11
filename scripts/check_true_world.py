import argparse
import json
import os
import time
from functools import lru_cache
import xml.etree.ElementTree as ET
import tempfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import coacd
import mujoco as mj
import numpy as np
import pybullet as pb
import torch
from scipy.cluster.vq import kmeans2
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import label
from scipy.sparse import coo_matrix, diags
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from genpoint3d.engine import Rounds, Search, solref
from genpoint3d.tools.kubric_models import fetch, shape
from genpoint3d.harness import score as harness_score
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
MJ_MAX_OVERLAP, MJ_START_OVERLAP = 1e-4, 1e-3
MJ_RUNGS = ("ceiling_copy_state", "qpos_qvel", "qpos_qvel_qacc", "pose_speed_spin", "pose_speed_spin_nudged_0.1mm", "pose_speed_spin_shape_moved_1mm",
            "pose_speed_spin_shape_one_hull", "pose_speed_spin_shape_path_g64-coacd-0.03-s0-raw", "pose_speed_spin_shape_path_g128-coacd-0.03-s0-raw")
GRIDS, LATTICE, EVAL_LATTICE, MCTS_ITERATIONS, SMOOTH_PULL, SMOOTH_PUSH = (64, 128), 256, 160, 50, 0.5, -0.53
PATH_PREFIX = "pose_speed_spin_shape_path_"
PATHS = {cells: f"g{cells}-coacd-0.03-s0-raw" for cells in GRIDS}
CHAMFER_POINTS, INSIDE_MARGIN = 30000, 3e-4
SPHERE_MASS, SPHERE_FRACTION, SPHERE_DROP, DENSITY_PROBE, REST_SECONDS = 0.05, 0.4, 0.03, 600.0, 3.0
CUP_NAMES = ("ACE_Coffee_Mug_Kristen_16_oz_cup", "Cole_Hardware_Mug_Classic_Blue", "Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White", "Cole_Hardware_Deep_Bowl_Good_Earth_1075",
             "Now_Designs_Bowl_Akita_Black", "Room_Essentials_Bowl_Turquiose", "Footed_Bowl_Sand", "Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total")
MJ_LIFT, MJ_SUBSTEPS = 0.005, 32
SEEN_TOLERANCE, MISS, FLOOR = 0.005, -2, -1
FIT_WINDOWS, FLIGHT_TOLERANCE, REST_TOLERANCE, ENGINE_FRAMES, ENGINE_POINTS = (6, 5, 4, 3), 3e-4, 1e-4, 3, 16
PRIOR_SPEED, PRIOR_SPIN, CONTACT_LOOKBACK = 1.0, 0.1, 2
FOOTPRINT = np.array([[0.0, 0.0]] + [[r * np.cos(a), r * np.sin(a)] for r in (0.25, 0.5, 0.75, 1.0) for a in np.arange(8) * np.pi / 4])
CUTOFFS_FUTURE = (6, 15)
BOX_HALF, BOX_DENSITY, BOX_MATERIAL, BOX_STARTS, SPHERE_DIRECTIONS = np.array([0.05, 0.035, 0.025]), 500.0, (0.5, 0.3), 100, 256
BOX_SHAPES = ("sharp", "margin_2mm", "mesh_2mm", "margin_5mm", "mesh_5mm")
BOX_RUNGS = {"qpos_qvel": (0.0, 0.0), "nudged_0.1mm": (1e-4, 0.0), "shape_moved_1mm": (0.0, 1e-3)}
GRAVITY = np.array([0.0, 0.0, -9.81])
HAND_HALF, HAND_MASS, HAND_GAP = (0.04, 0.04, 0.02), 1.0, 0.015
HOLD_FROM, HOLD_TO, HAND_KNOTS, HELD_MODELS = 14, 36, (0, 14, 20, 28, 36, 44, 52, 60), 5
LONG_CLIPS, LONG_KNOTS, WEARER_LOOK_AWAY = ("carry", "wearer"), (0.0, 0.19, 0.29, 0.43, 0.76, 0.83, 0.93, 1.0), 1.3
PERSON_PARTS = (("pelvis", -1, "root", (0.16, 0.11, 0.10)), ("torso", 0, "ball", (0.17, 0.11, 0.25)), ("head", 1, "ball", (0.09, 0.10, 0.12)),
                ("right_upper_arm", 1, "ball", (0.05, 0.05, 0.19)), ("right_forearm", 3, "hinge", (0.04, 0.04, 0.17)),
                ("left_upper_arm", 1, "ball", (0.05, 0.05, 0.19)), ("left_forearm", 5, "hinge", (0.04, 0.04, 0.17)),
                ("right_thigh", 0, "ball", (0.07, 0.07, 0.25)), ("right_shin", 7, "hinge", (0.055, 0.055, 0.24)),
                ("left_thigh", 0, "ball", (0.07, 0.07, 0.25)), ("left_shin", 9, "hinge", (0.055, 0.055, 0.24)))
PERSON_SIZES = [size for *_, size in PERSON_PARTS]
ARM, LEG, SPINE, SHOULDER, REACH, PERSON_POINTS = (0.34, 0.32), (0.45, 0.45), 0.42, 0.19, 0.5, 16
FACINGS = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5)
OBJECT_VIEW, PERSON_VIEW = ((1.4, 1.9), 0.2), ((2.2, 2.6), 0.8)
SMPLX_MODELS = Path.home() / "data/smplx/models"
SMPLX_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SMPLX_PART_JOINTS = (0, 6, 15, 17, 19, 16, 18, 2, 5, 1, 4)
SMPLX_GROUPS = ((0,), (3, 6, 9, 13, 14), (12, 15, 22, 23, 24), (17,), (19,), (16,), (18, 20, *range(25, 40)), (2,), (5, 8, 11), (1,), (4, 7, 10), (21, *range(40, 55)))
SMPLX_BONES = ((0, 12, "pelvis", "neck"), (12, 15, "neck", "head"), (17, 19, "right_shoulder", "right_elbow"), (19, 21, "right_elbow", "right_hand"), (16, 18, "left_shoulder", "left_elbow"),
               (18, 20, "left_elbow", "left_hand"), (2, 5, "right_hip", "right_knee"), (5, 8, "right_knee", "right_ankle"), (1, 4, "left_hip", "left_knee"), (4, 7, "left_knee", "left_ankle"))
SMPLX_STEPS, SMPLX_RATE, SMPLX_HEAD, SMPLX_WRIST, SMPLX_MIDDLE = 400, 0.03, 2, 21, 43
AMASS_FILE = Path.home() / "data/amass/HDM05/mm/HDM_mm_02-01_03_120_stageii.npz"
AMASS_START, AMASS_GRAB, AMASS_RELEASE = 5.1, (5.5, 6.0), (11.6, 11.8)
TABLE_THIN, TABLE_LEG, TABLE_HALF, TABLE_BEHIND = 0.04, 0.025, (0.25, 0.35), 0.08
CARRY_YAWS, CARRY_SHIFTS, CARRY_HIDDEN, CARRY_SAMPLE, CARRY_MARGIN = np.arange(24) * np.pi / 12, np.arange(-4, 5) * 0.2, 0.35, 16, 0.04
CUP_PENETRATION, CUP_TOUCH, CUP_FLOOR, CUP_BOX_RISE, CUP_FLUSH = 0.0025, 0.004, 0.005, 0.15, 0.002
CLIP_CUTOFFS, CLIP_SHAPES, RENDER_SIZE, SURFACE_GROUP, PIECE_GROUP, PERSON_GROUP = (8, 25), ("true", PATHS[64]), 512, 4, 3, 5
HELD_CUTOFFS = (8, 25, 38)
HELD_VARIANTS = ("drop", "throw", "place")
HELD_RUNGS = ("hand_as_free_body", "hand_path", "hand_path_held_by_derived_grip", "hand_path_held_by_stored_grip", "ceiling_copy_state")
WORLDS = 16
VERSIONS = 16
VERSION_RUNGS = ("pose_speed_spin_nudged_0.1mm", "pose_speed_spin_shape_moved_1mm")
CORRECTION_METHODS = ("true_values", "none", "random_best_of_k", "search_in_rounds", "least_squares")
CORRECTION_VALUES = ("mass", "friction", "bounce", "speed", "spin")
CORRECTION_RANGE = np.array([0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])
CORRECTION_LOW = np.array([0.1, 0.0, 0.0, *[-np.inf] * 6])
CORRECTION_HIGH = np.array([np.inf, 2.0, 1.0, *[np.inf] * 6])
CORRECTION_BUDGET, CORRECTION_CUTOFF, CORRECTION_BOX, LM_STEP, LM_FLOOR = 200, 15, 3.0, 0.01, 1e-3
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


def camera_path(rng, view):
    (near, far), aim = view
    az, dist, height = rng.uniform(0, 2 * np.pi), rng.uniform(near, far), rng.uniform(0.8, 1.2)
    sweep, rise, slide = rng.choice([-1, 1]) * rng.uniform(0.5, 0.8), rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15, 2)
    eyes, rots = [], []
    for t in np.arange(FRAMES) / (FRAMES - 1):
        a = az + sweep * t
        eye = np.array([dist * np.cos(a), dist * np.sin(a), height + rise * t])
        target = np.array([*(slide * t), aim])
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        eyes.append(eye)
        rots.append(np.stack([right, np.cross(forward, right), forward]))
    return np.array(eyes), np.array(rots)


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


def to_camera_batch(x, scene):
    return torch.from_numpy(to_cam(x, scene["eye"], scene["rot"])).float()[None]


def intrinsics(frames):
    return torch.tensor([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]]).float().expand(1, frames, 3, 3)


def moving_points(truth, scene):
    gt = to_camera_batch(truth, scene)
    moved = ((gt - gt[:, :1]).norm(dim=-1) / metres_per_px(gt[..., 2], intrinsics(len(truth)))).amax(1)
    owner = np.repeat(np.arange(len(scene["things"])), POINTS)
    return torch.tensor([bool(moved[0, owner == i].max() > MOVING_PX) for i in owner])


def apd(pred, truth, scene, mask):
    if not mask.any():
        return float("nan")
    return tapvid3d_metrics(to_camera_batch(pred, scene), to_camera_batch(truth, scene), torch.as_tensor(mask)[None], intrinsics(len(truth)), scaling="none", per_clip=True)["average_pts_within_thresh"].item()


def scores(pred, truth, scene, k):
    moving = moving_points(truth, scene)
    out = {}
    for name, (lo, hi) in HORIZONS.items():
        frames = torch.zeros(len(truth), dtype=torch.bool)
        frames[lo:hi + 1] = True
        frames[0] = False
        mask = frames[:, None] & moving[None]
        if mask.any():
            out[name] = apd(pred, truth, scene, mask)
    frames = torch.ones(len(truth), dtype=torch.bool)
    frames[0] = False
    out["all"] = apd(pred, truth, scene, frames[:, None] & moving[None])
    return out


def hull_volume_centroid(points):
    hull = ConvexHull(points)
    inside = points.mean(0)
    corners = points[hull.simplices] - inside
    volume = np.abs(np.linalg.det(corners)) / 6
    centroid = inside + (corners.sum(1) / 4 * volume[:, None]).sum(0) / volume.sum()
    return volume.sum(), centroid


def mj_parts(model_dir, sigma, rng):
    parts = []
    for line in (model_dir / "collision_geometry.obj").read_text().splitlines():
        word = line.split()
        if word[:1] == ["o"]:
            parts.append([])
        elif word[:1] == ["v"]:
            parts[-1].append([float(x) for x in word[1:4]])
    return moved_parts([np.array(part) for part in parts], sigma, rng)


def moved_parts(parts, sigma, rng):
    if not sigma:
        return parts
    measures = [hull_volume_centroid(part) for part in parts]
    volume = sum(v for v, _ in measures)
    centroid = sum(v * c for v, c in measures) / volume
    moved = []
    for part in parts:
        direction = rng.normal(size=part.shape)
        moved.append(part + sigma * direction / np.linalg.norm(direction, axis=1, keepdims=True))
    measures = [hull_volume_centroid(part) for part in moved]
    moved_volume = sum(v for v, _ in measures)
    moved_centroid = sum(v * c for v, c in measures) / moved_volume
    scale = (volume / moved_volume) ** (1 / 3)
    return [centroid + scale * (part - moved_centroid) for part in moved]


def mj_inertial(model_dir, mass):
    inertial = ET.parse(model_dir / "object.urdf").find(".//inertial")
    own = float(inertial.find("mass").get("value"))
    tensor = {k: float(v) * mass / own for k, v in inertial.find("inertia").attrib.items()}
    return [float(x) for x in inertial.find("origin").get("xyz").split()], [tensor[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]


def mj_spec(floor_material):
    spec = mj.MjSpec()
    spec.option.timestep = 1 / (FPS * MJ_SUBSTEPS)
    spec.option.gravity = [0, 0, -9.81]
    spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], friction=[floor_material[0], 0.005, 0.0001], solref=solref(floor_material[1]))
    return spec


def mj_build(things, floor_material, parts, home, ball=None, hand=None, margin=0.0, person=None, surfaces=None, tables=()):
    spec = mj_spec(floor_material)
    for centre, half, yaw in tables:
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=half, pos=centre, quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], friction=[floor_material[0], 0.005, 0.0001], solref=solref(floor_material[1]))
    if hand is not None:
        body = spec.worldbody.add_body(name="hand", pos=[50, 50, 5], mocap=hand != "free")
        if hand == "free":
            body.add_freejoint()
        body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=HAND_HALF, mass=HAND_MASS, friction=[0.5, 0.005, 0.0001], solref=solref(0.0))
    for j, size in enumerate(person or ()):
        body = spec.worldbody.add_body(name=f"part{j}", pos=[50, 50, 6 + j], mocap=True)
        if isinstance(size, list):
            for n, piece in enumerate(size):
                spec.add_mesh(name=f"part{j}_{n}", uservert=piece.flatten())
                body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"part{j}_{n}", friction=[0.5, 0.005, 0.0001], solref=solref(0.0))
        else:
            body.add_geom(type=mj.mjtGeom.mjGEOM_ELLIPSOID, size=size, friction=[0.5, 0.005, 0.0001], solref=solref(0.0))
    for i, t in enumerate(things):
        body = spec.worldbody.add_body(name=f"thing{i}", pos=[50 + 3 * i, 0, 2])
        body.add_freejoint()
        body.mass = t["mass"]
        body.explicitinertial = 1
        body.ipos, body.fullinertia = mj_inertial(fetch(t["name"], home), t["mass"])
        for j, part in enumerate(parts[i]):
            spec.add_mesh(name=f"thing{i}_{j}", uservert=part.flatten())
            body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"thing{i}_{j}", friction=[t["friction"], 0.005, 0.0001], solref=solref(t["bounce"]), margin=margin)
        if surfaces is not None:
            spec.add_mesh(name=f"visual{i}", uservert=surfaces[i][0].flatten(), userface=surfaces[i][1].flatten().astype(np.int32), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"visual{i}", contype=0, conaffinity=0, group=SURFACE_GROUP)
    if ball is not None:
        radius, mass, friction, bounce = ball
        body = spec.worldbody.add_body(name="ball", pos=[0, 0, 5])
        body.add_freejoint()
        body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=mass, friction=[friction, 0.005, 0.0001], solref=solref(bounce))
    if hand == "held":
        spec.add_equality(type=mj.mjtEq.mjEQ_WELD, name1="hand", name2="thing0", objtype=mj.mjtObj.mjOBJ_BODY, active=False, solref=[0.01, 1])
        spec.add_exclude(name="held_hand", bodyname1="thing0", bodyname2="hand")
        for j in range(len(person or ())):
            spec.add_exclude(name=f"held_part{j}", bodyname1="thing0", bodyname2=f"part{j}")
    return spec.compile()


def mj_address(m, i):
    body = m.body(f"thing{i}")
    return body.id, int(m.jnt_qposadr[body.jntadr[0]]), int(m.jnt_dofadr[body.jntadr[0]])


def mj_set_state(m, d, i, pose, speed, spin):
    body, q, v = mj_address(m, i)
    d.qpos[q:q + 3] = pose[:3, 3]
    d.qpos[q + 3:q + 7] = np.roll(quaternion(pose[:3, :3]), 1)
    com = pose[:3, 3] + pose[:3, :3] @ m.body_ipos[body]
    d.qvel[v:v + 3] = speed + np.cross(spin, pose[:3, 3] - com)
    d.qvel[v + 3:v + 6] = pose[:3, :3].T @ spin


def mj_read(m, d, i):
    body, q, v = mj_address(m, i)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(np.roll(d.qpos[q + 3:q + 7], -1)).as_matrix()
    pose[:3, 3] = d.qpos[q:q + 3]
    spin = pose[:3, :3] @ d.qvel[v + 3:v + 6]
    com = pose[:3, 3] + pose[:3, :3] @ m.body_ipos[body]
    return pose, d.qvel[v:v + 3] + np.cross(spin, com - pose[:3, 3]), spin, com


def hand_matrix(row):
    if len(row) == 7:
        return matrix(row[:3], np.roll(row[3:] / np.linalg.norm(row[3:]), -1))
    return matrix(row[:3], Rotation.from_euler("z", row[3]).as_quat())


def mj_set_hand(m, d, path, f, s, person=None):
    row = (1 - s / MJ_SUBSTEPS) * path[f] + s / MJ_SUBSTEPS * path[f + 1]
    d.mocap_pos[0] = row[:3]
    d.mocap_quat[0] = row[3:] / np.linalg.norm(row[3:]) if len(row) == 7 else [np.cos(row[3] / 2), 0, 0, np.sin(row[3] / 2)]
    if person is not None:
        rows = (1 - s / MJ_SUBSTEPS) * person[f] + s / MJ_SUBSTEPS * person[f + 1]
        d.mocap_pos[1:] = rows[:, :3]
        d.mocap_quat[1:] = rows[:, 3:] / np.linalg.norm(rows[:, 3:], axis=1, keepdims=True)


def mj_step_frame(m, d, path=None, f=0, person=None):
    for s in range(MJ_SUBSTEPS):
        if path is not None:
            mj_set_hand(m, d, path, f, s, person)
        mj.mj_step(m, d)


def mj_set_free_hand(m, d, path, k):
    pose, v = hand_matrix(path[k]), m.body("hand").jntadr[0]
    q, dof = int(m.jnt_qposadr[v]), int(m.jnt_dofadr[v])
    rate = (path[k + 1] - path[k - 1]) * FPS / 2
    d.qpos[q:q + 3] = pose[:3, 3]
    d.qpos[q + 3:q + 7] = np.roll(quaternion(pose[:3, :3]), 1)
    d.qvel[dof:dof + 3] = rate[:3]
    d.qvel[dof + 3:dof + 6] = [0, 0, rate[3]]


def mj_hold(m, d, scene, f, k, stored):
    grab, release = scene.get("grab", HOLD_FROM), scene.get("release", HOLD_TO)
    if f == release:
        d.eq_active[0] = 0
    if f == grab or (f == k and 0 <= grab < f and (release < 0 or f < release)):
        grip = scene["grip"] if stored else np.linalg.inv(hand_matrix(scene["hand"][f])) @ mj_read(m, d, 0)[0]
        m.eq_data[0, :3] = 0
        m.eq_data[0, 3:6] = grip[:3, 3]
        m.eq_data[0, 6:10] = np.roll(quaternion(grip[:3, :3]), 1)
        d.eq_active[0] = 1
        return grip


def mj_place(m, d, i, spot, rng):
    body = mj_address(m, i)[0]
    for _ in range(100):
        pos, orn = spot(rng)
        pose = matrix(pos, orn)
        mj_set_state(m, d, i, pose, np.zeros(3), np.zeros(3))
        mj.mj_forward(m, d)
        pairs = [(m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) for c in d.contact[:d.ncon]]
        if not any(body in pair for pair in pairs):
            return
    raise RuntimeError("no free place for an object")


def mj_deepest_overlap(m, d):
    worst, mover = 0.0, None
    for c in d.contact[:d.ncon]:
        if c.dist - c.includemargin < worst:
            worst, mover = c.dist - c.includemargin, (m.geom_bodyid[c.geom2], np.array(c.frame[:3]))
    return -worst, mover


class OverlapNotLifted(RuntimeError):
    pass


def mj_lift_overlaps(m, d, allowed):
    lifted = False
    for _ in range(50):
        mj.mj_forward(m, d)
        depth, mover = mj_deepest_overlap(m, d)
        if depth <= allowed + MJ_MAX_OVERLAP:
            return lifted
        body, normal = mover
        d.qpos[m.jnt_qposadr[m.body_jntadr[body]]:][:3] += normal * (depth - allowed)
        lifted = True
    raise OverlapNotLifted(f"overlap {depth * 1000:.2f} mm not lifted away")


def mj_resting_spot(rng, corners):
    orn = Rotation.random(random_state=rng.integers(1 << 31))
    xy = rng.uniform(-0.6, 0.6, 2)
    return [*xy, MJ_LIFT - (corners @ orn.as_matrix().T)[:, 2].min()], orn.as_quat().tolist()


def mj_dropped_spot(rng, corners, below):
    orn = Rotation.random(random_state=rng.integers(1 << 31))
    return [*(below[:2] + rng.uniform(-0.03, 0.03, 2)), below[2] + rng.uniform(0.3, 0.45) - (corners @ orn.as_matrix().T)[:, 2].min()], orn.as_quat().tolist()


def top_of(m, d, parts, i):
    pose = mj_read(m, d, i)[0]
    world = np.concatenate(parts[i]) @ pose[:3, :3].T + pose[:3, 3]
    return np.array([*(world[:, :2].min(0) + world[:, :2].max(0)) / 2, world[:, 2].max()])


def mj_thrown_spot(rng, corners):
    orn = Rotation.random(random_state=rng.integers(1 << 31))
    height = max(rng.uniform(0.3, 0.8), MJ_LIFT - (corners @ orn.as_matrix().T)[:, 2].min())
    return [*rng.uniform(-0.4, 0.4, 2), height], orn.as_quat().tolist()


def mesh_file(path):
    corners, walls = [], []
    for line in Path(path).read_text().splitlines():
        part = line.split()
        if part[:1] == ["v"]:
            corners.append([float(x) for x in part[1:4]])
        elif part[:1] == ["f"]:
            i = [int(x.split("/")[0]) - 1 for x in part[1:]]
            walls += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    return np.array(corners), np.array(walls)


def is_closed(corners, walls):
    welded = np.unique(corners.round(6), axis=0, return_inverse=True)[1].reshape(-1)[walls]
    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    forward = {tuple(e) for e in edges}
    return all((b, a) in forward for a, b in forward)


def occupancy(corners, walls, low, side, cells):
    h = side / cells
    tri = corners[walls]
    area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    keep = np.abs(area) > 1e-14
    tri, area = tri[keep], area[keep]
    if np.linalg.det(np.stack([tri[:, 0], tri[:, 1], tri[:, 2]], 1)).sum() < 0:
        area = -area
    start = low[:2] + np.array([1.3e-6, 0.7e-6]) * side + 0.5 * h
    first = np.ceil((tri[:, :, :2].min(1) - start) / h).astype(int).clip(0, cells)
    last = (np.floor((tri[:, :, :2].max(1) - start) / h).astype(int) + 1).clip(0, cells)
    count = (last - first).clip(0)
    per_tri = count[:, 0] * count[:, 1]
    diff = np.zeros(cells * cells * (cells + 1), np.float32)
    done = 0
    while done < len(tri):
        stop = done + max(1, int(np.searchsorted(np.cumsum(per_tri[done:]), 2e7)))
        t = np.repeat(np.arange(done, stop), per_tri[done:stop])
        local = np.arange(len(t)) - np.repeat(np.cumsum(per_tri[done:stop]) - per_tri[done:stop], per_tri[done:stop])
        ix, iy = first[t, 0] + local // count[t, 1], first[t, 1] + local % count[t, 1]
        a, b, c = tri[t, 0, :2], tri[t, 1, :2], tri[t, 2, :2]
        p = start + np.stack([ix, iy], 1) * h
        cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        l1 = cross(p - a, c - a) / cross(b - a, c - a)
        l2 = cross(b - a, p - a) / cross(b - a, c - a)
        hit = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        t, ix, iy, l1, l2 = t[hit], ix[hit], iy[hit], l1[hit], l2[hit]
        z = (1 - l1 - l2) * tri[t, 0, 2] + l1 * tri[t, 1, 2] + l2 * tri[t, 2, 2]
        above = np.ceil((z - low[2]) / h - 0.5).astype(int).clip(0, cells)
        column = (ix * cells + iy) * (cells + 1)
        sign = np.sign(area[t])
        diff += np.bincount(column, sign, len(diff)).astype(np.float32) - np.bincount(column + above, sign, len(diff)).astype(np.float32)
        done = stop
    return np.cumsum(diff.reshape(cells * cells, cells + 1), 1)[:, :cells].reshape(cells, cells, cells) > 0.5


def grid_cube(corners):
    side = float((corners.max(0) - corners.min(0)).max())
    return (corners.max(0) + corners.min(0)) / 2 - side / 2, side


def shape_grid(corners, walls, cells):
    low, side = grid_cube(corners)
    fine = occupancy(corners, walls, low, side, LATTICE).astype(np.float32)
    k = LATTICE // cells
    return fine.reshape(cells, k, cells, k, cells, k).mean((1, 3, 5)), low, side


def grid_mesh(fraction, low, side, level=0.5):
    cell = side / len(fraction)
    vertices, walls, _, _ = marching_cubes(np.pad(fraction, 1), level, spacing=(cell,) * 3)
    return vertices + low - cell / 2, walls[:, ::-1].copy()


def volume_centroid(vertices, walls):
    tri = vertices[walls]
    volume = np.linalg.det(tri) / 6
    return volume.sum(), (volume[:, None] * tri.sum(1) / 4).sum(0) / volume.sum()


def smoothed(vertices, walls, iterations):
    edges = np.concatenate([walls[:, [0, 1]], walls[:, [1, 2]], walls[:, [2, 0]]])
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices),) * 2).tocsr()
    adjacency.data[:] = 1
    adjacency = adjacency.maximum(adjacency.T)
    average = diags(1 / np.asarray(adjacency.sum(1)).ravel()) @ adjacency
    for _ in range(iterations):
        for weight in (SMOOTH_PULL, SMOOTH_PUSH):
            vertices = vertices + weight * (average @ vertices - vertices)
    return vertices


def fitted_mesh(fraction, low, side, true_volume, true_centroid):
    lo, hi = 0.2, 0.8
    for _ in range(12):
        level = (lo + hi) / 2
        vertices, walls = grid_mesh(fraction, low, side, level)
        if volume_centroid(vertices, walls)[0] > true_volume:
            lo = level
        else:
            hi = level
    return vertices + true_centroid - volume_centroid(vertices, walls)[1], walls


def convex_pieces_of(vertices, walls, threshold):
    start = time.time()
    pieces = coacd.run_coacd(coacd.Mesh(vertices, walls), threshold=threshold, preprocess_mode="off", mcts_iterations=MCTS_ITERATIONS, seed=0)
    return [np.asarray(v) for v, _ in pieces], time.time() - start


def path_file(name, text, home):
    return Path(home).parent / "true_world" / f"path_{text}" / f"{name}.npz"


def shape_path(name, home, text):
    at = path_file(name, text, home)
    if not at.exists():
        source, split, threshold, smooth, fit = text.split("-")
        corners, walls = mesh_file(fetch(name, Path(home)) / ("collision_geometry.obj" if source.startswith("c") else "visual_geometry.obj"))
        if source == "mesh":
            vertices, inverse = np.unique(corners.round(7), axis=0, return_inverse=True)
            faces = inverse.reshape(-1)[walls]
            faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        else:
            fraction, low, side = shape_grid(corners, walls, int(source[1:]))
            if fit == "volume":
                vertices, faces = fitted_mesh(fraction, low, side, *volume_centroid(corners, walls))
            else:
                vertices, faces = grid_mesh(fraction, low, side)
        if int(smooth[1:]):
            vertices = smoothed(vertices, faces, int(smooth[1:]))
        if split == "hull":
            pieces, seconds = [vertices], 0.0
        else:
            pieces, seconds = convex_pieces_of(vertices, faces, float(threshold))
        at.parent.mkdir(parents=True, exist_ok=True)
        temporary = at.with_name(f"{at.stem}.{os.getpid()}.tmp.npz")
        np.savez(temporary, seconds=seconds, **{f"p{i}": v for i, v in enumerate(pieces)})
        os.replace(temporary, at)
    saved = np.load(at)
    return [saved[f"p{i}"] for i in range(len(saved.files) - 1)], float(saved["seconds"])


def surface_samples(corners, walls, count, rng):
    tri = corners[walls]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    a, b = rng.random((2, count, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = tri[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])


def inside_convex(points, vertices, margin=0.0):
    equations = ConvexHull(vertices).equations
    if not len(points):
        return np.zeros(0, bool)
    return np.concatenate([(points[i:i + 100000] @ equations[:, :3].T + equations[:, 3] <= -margin).all(1) for i in range(0, len(points), 100000)])


def inside_union(points, pieces, margin=0.0):
    out = np.zeros(len(points), bool)
    for piece in pieces:
        near = (points >= piece.min(0)).all(1) & (points <= piece.max(0)).all(1) & ~out
        out[near] = inside_convex(points[near], piece, margin)
    return out


def chamfer_mm(a, b):
    return 500 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def union_surface(pieces, count, rng):
    samples = []
    for i, piece in enumerate(pieces):
        hull = ConvexHull(piece)
        points = surface_samples(piece, hull.simplices, count, rng)
        others = [q for j, q in enumerate(pieces) if j != i]
        samples.append(points[~inside_union(points, others, INSIDE_MARGIN)])
    return np.concatenate(samples)


def fidelity(job):
    name, home, grids = job
    rng = np.random.default_rng(0)
    corners, walls = mesh_file(fetch(name, Path(home)) / "visual_geometry.obj")
    true_pieces = mj_parts(fetch(name, Path(home)), 0.0, rng)
    low, side = grid_cube(corners)
    axis = low[:, None] + (np.arange(EVAL_LATTICE) + 0.5) * side / EVAL_LATTICE
    cells = np.stack(np.meshgrid(*axis, indexing="ij"), -1).reshape(-1, 3)
    truth = occupancy(corners, walls, low, side, EVAL_LATTICE).reshape(-1)
    hull = inside_convex(cells, corners)
    hollow = hull & ~truth
    truth_samples = surface_samples(corners, walls, CHAMFER_POINTS, rng)
    cell_volume = (side / EVAL_LATTICE) ** 3
    out = dict(name=name, closed=is_closed(corners, walls), faces=len(walls), true_volume=truth.sum() * cell_volume, hull_volume=hull.sum() * cell_volume, hollow_fraction=hollow.sum() / hull.sum(),
               hull_iou=truth.sum() / hull.sum(), longest=side, true_pieces=len(true_pieces))

    def measure(prefix, pieces, surface_points):
        union = inside_union(cells, pieces)
        out[f"{prefix}_iou"] = (union & truth).sum() / (union | truth).sum()
        out[f"{prefix}_hollow_kept"] = (hollow & ~union).sum() / max(hollow.sum(), 1)
        out[f"{prefix}_chamfer"] = chamfer_mm(surface_points, truth_samples)
        out[f"{prefix}_pieces"] = len(pieces)

    measure("true_pieces", true_pieces, union_surface(true_pieces, CHAMFER_POINTS // len(true_pieces) + 1, rng))
    out["hull_chamfer"] = chamfer_mm(surface_samples(corners, ConvexHull(corners).simplices, CHAMFER_POINTS, rng), truth_samples)
    for cells_per_side in grids:
        fraction, low, side = shape_grid(corners, walls, cells_per_side)
        vertices, faces = grid_mesh(fraction, low, side)
        out[f"grid{cells_per_side}_mesh_chamfer"] = chamfer_mm(surface_samples(vertices, faces, CHAMFER_POINTS, rng), truth_samples)
        pieces, seconds = shape_path(name, home, PATHS[cells_per_side])
        measure(f"grid{cells_per_side}", pieces, union_surface(pieces, CHAMFER_POINTS // len(pieces) + 1, rng))
        out[f"grid{cells_per_side}_seconds"] = seconds
    return out


def print_fidelity(rows):
    rows = sorted(rows, key=lambda r: -r["hollow_fraction"])
    concave = [r for r in rows if r["hollow_fraction"] > 0.15]
    print(f"{len(rows)} objects, {sum(r['closed'] for r in rows)} with a closed visual mesh, {len(concave)} concave (hollow over 15% of the hull)")
    for title, group in (("all", rows), ("concave", concave)):
        print(f"  {title}: {len(group)} objects")
        print(f"    {'':12}{'chamfer mm':>12}{'IoU':>8}{'hollow kept':>13}{'pieces':>8}{'seconds':>9}")
        mean = lambda key: np.mean([r[key] for r in group])
        print(f"    {'one hull':12}{mean('hull_chamfer'):12.2f}{mean('hull_iou'):8.3f}{0:13.3f}{1:8.1f}")
        print(f"    {'true pieces':12}{mean('true_pieces_chamfer'):12.2f}{mean('true_pieces_iou'):8.3f}{mean('true_pieces_hollow_kept'):13.3f}{mean('true_pieces_pieces'):8.1f}")
        for g in GRIDS:
            print(f"    {'grid ' + str(g):12}{mean(f'grid{g}_chamfer'):12.2f}{mean(f'grid{g}_iou'):8.3f}{mean(f'grid{g}_hollow_kept'):13.3f}{mean(f'grid{g}_pieces'):8.1f}{mean(f'grid{g}_seconds'):9.1f}")
            print(f"    {'  mesh only':12}{mean(f'grid{g}_mesh_chamfer'):12.2f}")
    for r in concave[:12]:
        print(f"  {r['name'][:46]:48} hollow {r['hollow_fraction']:.2f}  " + "  ".join(f"g{g}: iou {r[f'grid{g}_iou']:.3f} kept {r[f'grid{g}_hollow_kept']:.2f} pieces {r[f'grid{g}_pieces']} {r[f'grid{g}_seconds']:.1f}s" for g in GRIDS))
    for g in GRIDS:
        seconds = np.array([r[f"grid{g}_seconds"] for r in rows])
        print(f"  CoACD seconds, grid {g}: median {np.median(seconds):.1f}, 90th percentile {np.percentile(seconds, 90):.1f}, max {seconds.max():.1f}, total {seconds.sum():.0f}")


def pieces_for(name, home, which, rng):
    if which == "true":
        return mj_parts(fetch(name, Path(home)), 0.0, rng)
    if which == "hull":
        return [np.concatenate(mj_parts(fetch(name, Path(home)), 0.0, rng))]
    return shape_path(name, home, which)[0]


def probe_mass(name, home):
    corners, _ = mesh_file(fetch(name, Path(home)) / "collision_geometry.obj")
    return DENSITY_PROBE * float(ConvexHull(corners).volume) * 0.5


def engine_rest(job):
    name, home, which, seed = job
    rng = np.random.default_rng(seed)
    parts = pieces_for(name, home, which, rng)
    thing = dict(name=name, mass=probe_mass(name, home), friction=0.5, bounce=0.3)
    m = mj_build([thing], (0.5, 0.3), [parts], Path(home))
    d = mj.MjData(m)
    pos, orn = mj_resting_spot(rng, np.concatenate(parts))
    pos[0] = pos[1] = 0
    mj_set_state(m, d, 0, matrix(pos, orn), np.zeros(3), np.zeros(3))
    start_height = mj_read(m, d, 0)[3][2]
    speeds, heights, overlaps = [], [], []
    for _ in range(int(REST_SECONDS * FPS)):
        mj_step_frame(m, d)
        pose, speed, spin, com = mj_read(m, d, 0)
        speeds.append(np.linalg.norm(speed) + 0.1 * np.linalg.norm(spin))
        heights.append(com[2])
        overlaps.append(mj_deepest_overlap(m, d)[0])
    last = int(0.5 * FPS)
    return dict(name=name, which=which, finite=bool(np.isfinite(d.qpos).all()), exploded=bool(max(speeds) > 20 or max(heights) > start_height + 0.05),
                jitter=float(np.max(speeds[-last:])), sink_mm=float(np.max(overlaps[-last:]) * 1000), start_overlap_mm=float(overlaps[0] * 1000))


def open_cavity(name, home):
    corners, walls = mesh_file(fetch(name, Path(home)) / "visual_geometry.obj")
    low, side = grid_cube(corners)
    occ = occupancy(corners, walls, low, side, EVAL_LATTICE)
    axis = low[:, None] + (np.arange(EVAL_LATTICE) + 0.5) * side / EVAL_LATTICE
    cells = np.stack(np.meshgrid(*axis, indexing="ij"), -1).reshape(-1, 3)
    hollow = (inside_convex(cells, corners).reshape(occ.shape)) & ~occ
    best = None
    for axis_id in range(3):
        for sign in (1, -1):
            h = np.moveaxis(hollow, axis_id, 0)[::sign]
            o = np.moveaxis(occ, axis_id, 0)[::sign]
            blocked = np.maximum.accumulate(o[::-1], 0)[::-1]
            open_hollow = h & ~np.concatenate([blocked[1:], np.zeros_like(blocked[:1])])
            pieces, n = label(open_hollow)
            if n == 0:
                continue
            sizes = np.bincount(pieces.ravel())[1:]
            biggest = pieces == (1 + sizes.argmax())
            if best is None or sizes.max() > best[0]:
                best = (sizes.max(), axis_id, sign, np.argwhere(biggest))
    size, axis_id, sign, idx = best
    up = np.zeros(3)
    up[axis_id] = sign
    cell = side / EVAL_LATTICE
    full = np.zeros(occ.shape, bool)
    moved = np.moveaxis(full, axis_id, 0)[::sign]
    moved[tuple(idx.T)] = True
    cavity = np.argwhere(full)
    centre = low + (cavity.mean(0) + 0.5) * cell
    rim_cells = (idx[:, 0] == idx[:, 0].max()).sum()
    opening = float(np.sqrt(rim_cells * cell * cell / np.pi))
    return up, centre, SPHERE_FRACTION * opening


def engine_sphere(job):
    name, home, which = job
    rng = np.random.default_rng(0)
    up, centre, radius = open_cavity(name, home)
    parts = pieces_for(name, home, which, rng)
    thing = dict(name=name, mass=probe_mass(name, home), friction=0.5, bounce=0.3)
    m = mj_build([thing], (0.5, 0.3), [parts], Path(home), ball=(radius, SPHERE_MASS, 0.5, 0.3))
    d = mj.MjData(m)
    rot = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    lift = MJ_LIFT - (np.concatenate(parts) @ rot.T)[:, 2].min()
    mj_set_state(m, d, 0, matrix([0, 0, lift], Rotation.from_matrix(rot).as_quat().tolist()), np.zeros(3), np.zeros(3))
    ball = m.body("ball")
    ball_q = int(m.jnt_qposadr[ball.jntadr[0]])
    d.qpos[ball_q:ball_q + 3] = [0, 0, 5]
    d.qpos[ball_q + 3] = 1
    mj.mj_forward(m, d)
    for _ in range(int(0.5 * FPS)):
        mj_step_frame(m, d)
    pose = mj_read(m, d, 0)[0]
    target = pose[:3, :3] @ centre + pose[:3, 3]
    settled = np.concatenate(parts) @ pose[:3, :3].T + pose[:3, 3]
    rim = settled[:, 2].max()
    d.qpos[ball_q:ball_q + 3] = [target[0], target[1], rim + radius + SPHERE_DROP]
    d.qvel[:] = 0
    mj.mj_forward(m, d)
    inside_now = []
    for _ in range(int(REST_SECONDS * FPS)):
        mj_step_frame(m, d)
        position = d.qpos[ball_q:ball_q + 3].copy()
        inside_now.append(bool(radius + 0.002 < position[2] < rim - 0.5 * radius and (position[:2] > settled[:, :2].min(0)).all() and (position[:2] < settled[:, :2].max(0)).all()))
    return dict(name=name, which=which, radius_mm=radius * 1000, inside=inside_now[-1], stays=all(inside_now[-FPS:]), above_floor_mm=float(position[2] * 1000))


def run_shape_grid(args, names, home):
    with Pool(args.workers, maxtasksperchild=1) as pool:
        rows = pool.map(fidelity, [(n, str(home), GRIDS) for n in names], chunksize=1)
    Path(args.out).write_text(json.dumps(rows, default=float))
    print_fidelity(rows)


def run_shape_engine(args, names, home):
    with Pool(args.workers) as pool:
        rest, cups = [], []
        for x in pool.imap_unordered(engine_rest, [(n, str(home), w, i) for i, n in enumerate(names) for w in ("true", *PATHS.values())]):
            rest.append(x)
            print(f"rest {len(rest)} {x['name']} {x['which']}", flush=True)
        for x in pool.imap_unordered(engine_sphere, [(n, str(home), w) for n in CUP_NAMES for w in ("true", *PATHS.values(), "hull")]):
            cups.append(x)
            print(f"sphere {len(cups)} {x['name']} {x['which']}", flush=True)
    Path(args.out).write_text(json.dumps(dict(rest=rest, cups=cups), default=float))
    for w in ("true", *PATHS.values()):
        r = [x for x in rest if x["which"] == w]
        print(f"  rest {w:5} {len(r)} bodies: exploded {sum(x['exploded'] or not x['finite'] for x in r)}, jitter over 5 mm/s equivalent {sum(x['jitter'] > 5e-3 for x in r)}, "
              f"sink over 1 mm {sum(x['sink_mm'] > 1 for x in r)}, worst sink {max(x['sink_mm'] for x in r):.3f} mm, median jitter {np.median([x['jitter'] for x in r]) * 1000:.2f} mm/s")
    for x in cups:
        print(f"  sphere {x['name'][:40]:42} {x['which']:5} radius {x['radius_mm']:.1f} mm  inside {x['inside']}  stays {x['stays']}  ball height {x['above_floor_mm']:.1f} mm")


def hand_path(variant, rng, poses, parts, viewer=None):
    extent = lambda i: (lambda w: (w.min(0), w.max(0)))(np.concatenate(parts[i]) @ poses[i][:3, :3].T + poses[i][:3, 3])
    (low, high), (low2, high2) = extent(0), extent(1)
    grip = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] + HAND_GAP + HAND_HALF[2]])
    lift = np.array([0, 0, 0.5])
    angle = rng.uniform(0, 2 * np.pi)
    way = np.array([np.cos(angle), np.sin(angle), 0.0])
    away = way * rng.uniform(0.3, 0.5)
    if variant == "drop":
        knots = [grip + lift, grip, grip + lift, grip + away / 2 + lift, grip + away + lift, grip + away + lift * 1.6, grip + away + lift * 2.2, grip + away + lift * 2.4]
    if variant == "throw":
        arc = lambda along, up: grip + way * along + np.array([0, 0, up])
        knots = [grip + lift, grip, arc(0, 0.3), arc(-0.3, 0.3), arc(0.5, 0.5), arc(0.9, 0.7), arc(0.9, 0.9), arc(0.9, 0.9)]
    if variant == "place":
        site = np.array([(low2[0] + high2[0]) / 2, (low2[1] + high2[1]) / 2, high2[2] + HAND_GAP - (low[2] - grip[2])])
        knots = [grip + lift, grip, grip + lift, site + lift, site, site + [0, 0, 0.3], site + [0, 0, 0.5], site + [0, 0, 0.5]]
    if variant in LONG_CLIPS:
        if variant == "carry":
            way = np.array([*(grip - viewer)[:2], 0.0])
            way /= np.linalg.norm(way)
        site = grip + way * rng.uniform(0.7, 1.0)
        knots = [grip + lift, grip, grip + lift, grip + 0.25 * way + lift, site + lift, site, site + lift, site + 1.2 * lift]
    yaw0 = rng.uniform(-0.8, 0.8)
    yaw1 = yaw0 + rng.uniform(-1, 1)
    yaws = [0, yaw0, yaw0, (yaw0 + yaw1) / 2, yaw1, yaw1, yaw1, yaw1]
    return PchipInterpolator(HAND_KNOTS, np.column_stack([np.array(knots), yaws]), axis=0)(np.arange(FRAMES + 1))


def set_clip_length(seconds):
    global FRAMES, HAND_KNOTS, HOLD_FROM, HOLD_TO
    FRAMES = round(seconds * FPS)
    HAND_KNOTS = tuple(round(FRAMES * x) for x in LONG_KNOTS)
    HOLD_FROM, HOLD_TO = HAND_KNOTS[1], HAND_KNOTS[5]


def facing_profile(hand):
    way = hand[HAND_KNOTS[4], :2] - hand[HAND_KNOTS[1], :2]
    ahead = np.arctan2(way[1], way[0])
    side = ahead + np.pi / 2
    return PchipInterpolator(HAND_KNOTS, [side, side, side, ahead, ahead, ahead, side, side])(np.arange(FRAMES + 1))


def hand_on_wrist(skeleton, hand):
    return box_on_wrist(skeleton, hand_matrix(hand[HOLD_FROM]), HOLD_FROM)


def box_on_wrist(skeleton, box, frame):
    boxes = wrist_boxes(skeleton[:, SMPLX_WRIST], box, frame)
    quats = np.roll(Rotation.from_matrix(boxes[:, :3, :3]).as_quat(), 1, axis=1)
    for f in range(1, len(quats)):
        quats[f] *= np.sign(quats[f] @ quats[f - 1])
    return np.column_stack([boxes[:, :3, 3], quats])


def wrist_boxes(wrist, box, frame):
    return wrist @ np.linalg.inv(wrist[frame]) @ box


def wearer_camera(head, facing, hand):
    ahead = np.stack([np.cos(facing), np.sin(facing), np.zeros_like(facing)], 1)
    eye = head + 0.1 * ahead + [0.0, 0.0, 0.06]
    turned = np.stack([np.cos(facing + WEARER_LOOK_AWAY), np.sin(facing + WEARER_LOOK_AWAY), np.zeros_like(facing)], 1)
    k = HAND_KNOTS
    away = PchipInterpolator([0, k[3], k[3] + 10, k[4] - 10, k[4], FRAMES], [0, 0, 1, 1, 0, 0])(np.arange(len(head)))[:, None]
    target = (1 - away) * hand[:len(head), :3] + away * (eye + 2.0 * turned - [0.0, 0.0, 0.4])
    forward = (target - eye) / np.linalg.norm(target - eye, axis=1, keepdims=True)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return eye, np.stack([right, np.cross(forward, right), forward], 1)


def bone(a, b, side):
    z = (b - a) / np.linalg.norm(b - a)
    x = side - z * (side @ z)
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    out[:3, 3] = (a + b) / 2
    return out


def two_bone(start, end, lengths, pole):
    gap = end - start
    d = np.clip(np.linalg.norm(gap), abs(lengths[0] - lengths[1]) + 1e-3, sum(lengths) - 1e-6)
    u = gap / np.linalg.norm(gap)
    n = pole - u * (pole @ u)
    n /= np.linalg.norm(n)
    cos = (lengths[0] ** 2 + d ** 2 - lengths[1] ** 2) / (2 * lengths[0] * d)
    mid = start + lengths[0] * (cos * u + np.sqrt(1 - cos ** 2) * n)
    tip = mid + lengths[1] * (end - mid) / np.linalg.norm(end - mid)
    return mid, tip, np.cross(u, n)


def person_joints(row, facing):
    up = np.array([0.0, 0.0, 1.0])
    ahead = np.array([np.cos(facing), np.sin(facing), 0.0])
    right = np.cross(ahead, up)
    wrist = row[:3] + [0, 0, HAND_HALF[2]]
    lower = np.clip((1.0 - row[2]) / 0.85, 0, 1)
    tilt, hip = 0.15 + 1.2 * lower, 0.95 - 0.3 * lower
    spine = np.sin(tilt) * ahead + np.cos(tilt) * up
    rise = hip + SPINE * np.cos(tilt) - wrist[2]
    back = SPINE * np.sin(tilt) + np.sqrt(max(REACH ** 2 - rise ** 2, 0.0))
    root = wrist - back * ahead - SHOULDER * right
    root[2] = 0.0
    pelvis = root + hip * up
    neck = pelvis + SPINE * spine
    elbow, hand_end, hinge = two_bone(neck + SHOULDER * right, wrist, ARM, -0.3 * ahead + 0.6 * right - 0.4 * up)
    left_elbow = neck - SHOULDER * right - ARM[0] * up + 0.04 * ahead
    joints = dict(up=up, ahead=ahead, right=right, spine=spine, wrist=wrist, pelvis=pelvis, neck=neck, head=neck + 0.26 * spine, right_shoulder=neck + SHOULDER * right, right_elbow=elbow,
                  right_hand=hand_end, hinge=hinge, left_shoulder=neck - SHOULDER * right, left_elbow=left_elbow, left_hand=left_elbow - ARM[1] * up + 0.08 * ahead)
    for side, name in ((1, "right"), (-1, "left")):
        hip_joint = pelvis + 0.1 * side * right - 0.05 * up
        knee, ankle, knee_axis = two_bone(hip_joint, root + 0.12 * side * right + 0.05 * ahead, LEG, ahead)
        joints |= {f"{name}_hip": hip_joint, f"{name}_knee": knee, f"{name}_ankle": ankle, f"{name}_knee_axis": knee_axis}
    return joints


def person_pose(row, facing):
    j = person_joints(row, facing)
    up, right = j["up"], j["right"]
    out = [bone(j["pelvis"] - 0.1 * up, j["pelvis"] + 0.1 * up, right), bone(j["pelvis"], j["neck"], right), bone(j["neck"], j["head"], right),
           bone(j["right_shoulder"], j["right_elbow"], j["hinge"]), bone(j["right_elbow"], j["right_hand"], j["hinge"]), bone(j["left_shoulder"], j["left_elbow"], right), bone(j["left_elbow"], j["left_hand"], right)]
    for name in ("right", "left"):
        out += [bone(j[f"{name}_hip"], j[f"{name}_knee"], j[f"{name}_knee_axis"]), bone(j[f"{name}_knee"], j[f"{name}_ankle"], j[f"{name}_knee_axis"])]
    return np.array(out), float(np.linalg.norm(j["right_hand"] - j["wrist"]))


def person_rows(hand, facing):
    rows, gaps = [], []
    for row, face in zip(hand, np.broadcast_to(facing, len(hand))):
        poses, gap = person_pose(row, face)
        quat = np.roll(Rotation.from_matrix(poses[:, :3, :3]).as_quat(), 1, axis=1)
        if rows:
            quat *= np.sign((quat * rows[-1][:, 3:]).sum(1, keepdims=True))
        rows.append(np.concatenate([poses[:, :3, 3], quat], 1))
        gaps.append(gap)
    return np.array(rows), max(gaps)


def person_matrices(rows, hand):
    out = np.zeros((len(rows), len(PERSON_PARTS) + 1, 4, 4))
    out[:, :-1] = np.eye(4)
    out[:, :-1, :3, :3] = Rotation.from_quat(np.roll(rows[..., 3:], -1, axis=-1).reshape(-1, 4)).as_matrix().reshape(len(rows), -1, 3, 3)
    out[:, :-1, :3, 3] = rows[..., :3]
    out[:, -1] = [hand_matrix(row) for row in hand]
    return out


def inside_part(world, matrices, j):
    local = np.einsum("fji,fnj->fni", matrices[:, j, :3, :3], world - matrices[:, j, None, :3, 3])
    if j == len(PERSON_PARTS):
        return (np.abs(local) < np.array(HAND_HALF)).all(-1)
    return ((local / np.array(PERSON_SIZES[j])) ** 2).sum(-1) < 1.0


def person_surface(rng, matrices):
    out = []
    for j in range(len(PERSON_PARTS) + 1):
        count = 50 * PERSON_POINTS
        if j < len(PERSON_PARTS):
            ray = rng.normal(size=(count, 3))
            local = ray / np.linalg.norm(ray, axis=1, keepdims=True) * np.array(PERSON_SIZES[j])
        else:
            face = rng.integers(3, size=count)
            local = rng.uniform(-1, 1, (count, 3))
            local[np.arange(count), face] = rng.choice([-1, 1], count)
            local *= np.array(HAND_HALF)
        world = local @ matrices[:, j, :3, :3].transpose(0, 2, 1) + matrices[:, j, None, :3, 3]
        outer = ~np.any([inside_part(world, matrices, other).any(0) for other in range(len(PERSON_PARTS) + 1) if other != j], 0) & (world[..., 2].min(0) > SEEN_TOLERANCE)
        assert outer.sum() >= PERSON_POINTS, f"part {j}: {outer.sum()} outer points"
        out.append(local[outer][:PERSON_POINTS])
    return out


def person_guess(rows, hand, k, still):
    rows, hand = rows.copy(), hand.copy()
    steps = np.arange(1, len(rows) - k)[:, None]
    if still:
        rows[k + 1:], hand[k + 1:] = rows[k], hand[k]
        return rows, hand
    hand[k + 1:] = hand[k] + steps * (hand[k] - hand[k - 1])
    rows[k + 1:, :, :3] = rows[k, :, :3] + steps[:, :, None] * (rows[k, :, :3] - rows[k - 1, :, :3])
    turn = lambda q: Rotation.from_quat(np.roll(q, -1, axis=-1))
    rate = (turn(rows[k, :, 3:]) * turn(rows[k - 1, :, 3:]).inv()).as_rotvec()
    for n, f in enumerate(range(k + 1, len(rows)), 1):
        rows[f, :, 3:] = np.roll((Rotation.from_rotvec(rate * n) * turn(rows[k, :, 3:])).as_quat(), 1, axis=-1)
        rows[f, :, 3:] *= np.sign((rows[f, :, 3:] * rows[f - 1, :, 3:]).sum(1, keepdims=True))
    return rows, hand


@lru_cache(maxsize=1)
def smplx_body():
    import smplx
    from smplx.lbs import batch_rodrigues
    model = smplx.create(str(SMPLX_MODELS), model_type="smplx", gender="neutral", ext="npz", use_pca=False, flat_hand_mean=True, num_betas=10)
    model.posedirs.zero_()
    with torch.no_grad():
        rest = model()
    vertices, joints = rest.vertices[0].numpy(), rest.joints[0, :55].numpy()
    weights = model.lbs_weights.numpy()
    label = np.full(len(vertices), -1)
    for j, group in enumerate(SMPLX_GROUPS):
        label[np.isin(weights.argmax(1), group)] = j
    assert (label >= 0).all(), "vertex outside every person part"
    centres, sizes = [], []
    for j, k in enumerate(SMPLX_PART_JOINTS):
        low, high = np.percentile(vertices[label == j] - joints[k], [2, 98], axis=0)
        centres.append((low + high) / 2)
        sizes.append((high - low) / 2)
    return dict(model=model, rodrigues=batch_rodrigues, parents=model.parents.tolist(), vertices=vertices, joints=joints, weights=weights, label=label, faces=model.faces.astype(np.int32),
                centres=np.array(centres), sizes=[tuple(s) for s in sizes], heights={k: float(joints[k, 1] - vertices[:, 1].min()) for k in (7, 8, 10, 11)})


def smplx_posed(body, orient, pose, transl, betas=None, hands=None):
    zero = lambda size: torch.zeros(len(orient), size)
    betas = zero(10) if betas is None else betas
    left, right = (zero(45), zero(45)) if hands is None else (hands[:, :45], hands[:, 45:])
    out = body["model"](global_orient=orient, body_pose=pose, transl=transl, betas=betas, expression=zero(10), jaw_pose=zero(3), leye_pose=zero(3), reye_pose=zero(3),
                        left_hand_pose=left, right_hand_pose=right, return_full_pose=True)
    rot = body["rodrigues"](out.full_pose.reshape(-1, 3)).reshape(len(orient), -1, 3, 3)
    chain = [rot[:, 0]]
    for k in range(1, rot.shape[1]):
        chain.append(chain[body["parents"][k]] @ rot[:, k])
    return out.vertices, out.joints[:, :55], torch.stack(chain, 1)


def smplx_fit(hand, facing):
    body = smplx_body()
    facings = np.broadcast_to(facing, len(hand))
    targets = [person_joints(row, face) for row, face in zip(hand, facings)]
    target = lambda key: torch.tensor(np.array([j[key] for j in targets]), dtype=torch.float32)
    start = (Rotation.from_euler("z", np.asarray(facings, dtype=float)[:, None]) * Rotation.from_matrix(SMPLX_TO_WORLD)).as_rotvec()
    for f in range(1, len(start)):
        other = start[f] - 2 * np.pi * start[f] / np.linalg.norm(start[f])
        start[f] = min((start[f], other), key=lambda r: np.linalg.norm(r - start[f - 1]))
    orient = torch.tensor(start, dtype=torch.float32, requires_grad=True)
    pose = torch.zeros(len(hand), 63, requires_grad=True)
    transl = (target("pelvis") - torch.tensor(body["joints"][0])).requires_grad_()
    palm = torch.tensor(hand[:, :3], dtype=torch.float32)
    bones = [(a, b, target(tb) - target(ta)) for a, b, ta, tb in SMPLX_BONES]
    ankles = [(k, target(key)) for k, key in ((8, "right_ankle"), (7, "left_ankle"))]
    optimiser = torch.optim.Adam([orient, pose, transl], lr=SMPLX_RATE)
    for _ in range(SMPLX_STEPS):
        vertices, joints, _ = smplx_posed(body, orient, pose, transl)
        loss = 10000 * ((joints[:, 21] + joints[:, 43]) / 2 - palm).square().sum(1).mean()
        loss = loss + 100 * ((joints[:, 43, 2] - joints[:, 21, 2]).square() + (joints[:, 40, 2] - joints[:, 46, 2]).square()).mean()
        for a, b, way in bones:
            loss = loss + 0.3 * (1 - torch.nn.functional.cosine_similarity(joints[:, b] - joints[:, a], way, dim=1)).mean()
        for k, ankle in ankles:
            loss = loss + 100 * (joints[:, k, :2] - ankle[:, :2]).square().sum(1).mean()
        for k, height in body["heights"].items():
            loss = loss + 100 * (joints[:, k, 2] - height).square().mean()
        loss = loss + 1000 * torch.relu(-vertices[..., 2]).square().sum(1).mean()
        loss = loss + 1e-3 * pose.square().sum(1).mean() + 10 * sum((x[1:] - x[:-1]).square().sum(1).mean() for x in (orient, pose, transl))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        vertices, joints, chain = (x.numpy() for x in smplx_posed(body, orient, pose, transl))
    return vertices, joints, chain


def smplx_person(hand, facing, rng):
    vertices, joints, chain = smplx_fit(hand, facing)
    palm = np.linalg.norm((joints[:, SMPLX_WRIST] + joints[:, SMPLX_MIDDLE]) / 2 - hand[:, :3], axis=1)
    return smplx_person_rows(vertices, joints, chain, hand, palm, rng)


def smplx_person_rows(vertices, joints, chain, hand, palm, rng):
    body = smplx_body()
    rows = np.zeros((len(hand), len(SMPLX_PART_JOINTS), 7))
    for j, k in enumerate(SMPLX_PART_JOINTS):
        rows[:, j, :3] = joints[:, k] + chain[:, k] @ body["centres"][j]
        quat = np.roll(Rotation.from_matrix(chain[:, k]).as_quat(), 1, axis=1)
        for f in range(1, len(quat)):
            quat[f] *= np.sign(quat[f] @ quat[f - 1])
        rows[:, j, 3:] = quat
    chosen = [rng.choice(np.flatnonzero(body["label"] == j), PERSON_POINTS, replace=False) for j in range(len(SMPLX_GROUPS))]
    tracks = vertices[:FRAMES, np.concatenate(chosen)].astype(np.float64)
    first = person_matrices(rows[:1], hand[:1])[0]
    points = [(vertices[0, c] - first[j, :3, 3]) @ first[j, :3, :3] for j, c in enumerate(chosen)]
    fit = dict(palm_mm_max=float(1000 * palm.max()), palm_mm_median=float(1000 * np.median(palm)), lowest_mm=float(1000 * vertices[..., 2].min()), highest_mm=float(1000 * vertices[..., 2].max()))
    skeleton = np.tile(np.eye(4), (*chain.shape[:2], 1, 1))
    skeleton[..., :3, :3], skeleton[..., :3, 3] = chain, joints
    return rows, float(palm.max()), points, tracks, vertices[:FRAMES].astype(np.float32), fit, skeleton


def amass_motion():
    data = np.load(AMASS_FILE)
    assert data["mocap_frame_rate"] == 120
    idx = np.rint((AMASS_START + np.arange(FRAMES + 1) / FPS) * 120).astype(int)
    assert idx[-1] < len(data["trans"]), "the window runs past the recording"
    pick = lambda key: torch.tensor(data[key][idx], dtype=torch.float32)
    betas = data["betas"][:10]
    with torch.no_grad():
        vertices, joints, chain = (x.numpy() for x in smplx_posed(smplx_body(), pick("root_orient"), pick("pose_body"), pick("trans"), torch.tensor(betas, dtype=torch.float32)[None].repeat(len(idx), 1), pick("pose_hand")))
    floor = vertices[..., 2].min()
    vertices[..., 2] -= floor
    joints[..., 2] -= floor
    return vertices, joints, chain, betas


def smplx_rest(betas):
    with torch.no_grad():
        out = smplx_body()["model"](betas=torch.tensor(betas, dtype=torch.float32)[None])
    return dict(vertices=out.vertices[0].numpy(), joints=out.joints[0, :55].numpy())


def slowest_frame(point, span):
    low, high = (round((t - AMASS_START) * FPS) for t in span)
    return low + int(np.linalg.norm(np.diff(point, axis=0), axis=1)[low:high].argmin())


def turn_z(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def table_boxes(centre, yaw, top):
    full = lambda xy, z, half: (np.array([*xy, z]), np.array(half), yaw)
    if top <= TABLE_THIN:
        return [full(centre, top / 2, [*TABLE_HALF, top / 2])]
    out = [full(centre, top - TABLE_THIN / 2, [*TABLE_HALF, TABLE_THIN / 2])]
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append(full(centre + turn_z(yaw) @ (np.array([sx, sy]) * (np.array(TABLE_HALF) - TABLE_LEG)), (top - TABLE_THIN) / 2, [TABLE_LEG, TABLE_LEG, (top - TABLE_THIN) / 2]))
    return out


def inside_boxes(points, boxes, margin):
    out = np.zeros(len(points), dtype=bool)
    for centre, half, yaw in boxes:
        local = (points - centre) @ np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        out |= (np.abs(local) < half + margin).all(1)
    return out


def hull_planes(pieces):
    return [ConvexHull(p).equations for p in pieces]


def piece_distance(points, planes):
    return np.min([(points @ eq[:, :3].T + eq[:, 3]).max(1) for eq in planes], 0)


def cup_grip(setup):
    grab, release = setup["grab"], setup["release"]
    wrist = np.tile(np.eye(4), (FRAMES + 1, 1, 1))
    wrist[:, :3, :3], wrist[:, :3, 3] = setup["chain"][:, SMPLX_WRIST], setup["joints"][:, SMPLX_WRIST]
    relative = wrist @ np.linalg.inv(wrist[grab])
    hand = setup["hand_vertices"]
    frames = list(range(grab, release + 1, 30))
    back = np.concatenate([np.einsum("ji,nj->ni", relative[f, :3, :3], hand[f, ::2] - relative[f, :3, 3]) for f in frames])
    rot = setup["pose0"][:3, :3]
    base = setup["pose0"][:3, 3] + setup["palm"][grab] - setup["centre"]
    q = (back - base) @ rot
    planes = setup["planes"]
    corners = setup["local_corners"]
    hand_low_grab, hand_low_release = hand[grab, :, 2].min(), hand[release - 30:release + 1, :, 2].min()
    steps = np.arange(-8, 9) * 0.01
    best = None
    for dx in steps:
        for dy in steps:
            for dz in steps:
                shift = np.array([dx, dy, dz]) @ rot
                sd = piece_distance(q - shift, planes)
                pen = -sd.min()
                if pen > CUP_PENETRATION:
                    continue
                touch = ((sd >= 0) & (sd < CUP_TOUCH)).sum()
                if touch == 0:
                    continue
                cup = np.eye(4)
                cup[:3, :3], cup[:3, 3] = rot, base + [dx, dy, dz]
                heights = (np.einsum("fij,nj->fni", (relative @ cup)[grab:release + 1, :3, :3], corners) + (relative @ cup)[grab:release + 1, None, :3, 3])[..., 2].min(1)
                if heights.min() < CUP_FLOOR or heights[0] > hand_low_grab + CUP_FLUSH or heights.min() > hand_low_release + CUP_FLUSH:
                    continue
                score = touch - 1e-3 * np.linalg.norm([dx, dy, dz]) * 1e3
                if best is None or score > best[0]:
                    best = (score, cup, pen, touch)
    assert best is not None, "no cup offset touches the closed hand without penetrating it"
    return best[1], relative, best[2], best[3]


def carry_candidate(setup, yaw, shift):
    spin = turn_z(yaw)
    move = lambda x: np.concatenate([(x[..., :2] - setup["pelvis"]) @ spin.T + shift, x[..., 2:]], -1)
    palm, root = move(setup["palm"]), move(setup["joints"][:, 0])
    grab, release = setup["grab"], setup["release"]
    toward = [palm[f, :2] - root[f, :2] for f in (grab, release)]
    if min(np.linalg.norm(x) for x in toward) < 0.1:
        return None
    spin3 = np.block([[spin, np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]])
    place = np.eye(4)
    place[:3, :3] = spin3
    place[:2, 3] = shift - spin @ setup["pelvis"]
    carried, boxes = place @ setup["carried"], place @ setup["boxes"]
    cup = carried[grab]
    held = np.einsum("fij,nj->fni", carried[grab:release + 1, :3, :3], setup["local"]) + carried[grab:release + 1, None, :3, 3]
    top_one = held[0, :, 2].min()
    top_two = held[..., 2].min()
    inner = setup["pose0"][:3, :3].T @ (setup["centre"] - setup["pose0"][:3, 3])
    cup_at = lambda f: carried[min(f, release), :3, :3] @ inner + carried[min(f, release), :3, 3]
    tables = []
    for at, way, top in ((cup_at(grab)[:2], toward[0], top_one), (cup_at(release)[:2], toward[1], top_two)):
        unit = way / np.linalg.norm(way)
        tables += table_boxes(at + unit * (TABLE_HALF[0] - TABLE_BEHIND), np.arctan2(unit[1], unit[0]), top - 0.0005)
    body = move(setup["sample"]).reshape(-1, 3)
    if inside_boxes(body, tables, -0.01).any():
        return None
    for low, high, top in setup["others"]:
        near = body[:, 2] < top + 0.05
        if ((body[near, :2] > low - 0.12) & (body[near, :2] < high + 0.12)).all(1).any():
            return None
        probe = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (0.0, top)] + [[*(low + high) / 2, top / 2]])
        if inside_boxes(probe, tables, 0.12).any():
            return None
    eye, rot = setup["eye"], setup["rot"]
    framed = lambda point, f, margin: (lambda c: c[2] > NEAR and (pixels(c) > margin * SIZE).all() and (pixels(c) < (1 - margin) * SIZE).all())(to_cam(point, eye[f], rot[f]))
    if not all(framed(carried[f, :3, 3], f, CARRY_MARGIN) for f in (grab, release, *range(grab, release, 12))) or not all(framed(root[f], f, 0.0) for f in range(0, FRAMES, 6)):
        return None
    for f in (0, *range(grab, FRAMES, 8)):
        way = cup_at(f) - eye[f]
        along = eye[f] + way * np.linspace(0, 1 - 0.1 / np.linalg.norm(way), 40)[:, None]
        if inside_boxes(along, tables, 0.0).any():
            return None
    hidden = []
    for f in range(grab, release + 1, 8):
        start, end = eye[f], cup_at(f)
        segment = end - start
        length = np.linalg.norm(segment)
        rel = move(setup["vertices"][f, ::CARRY_SAMPLE]) - start
        along = rel @ segment / length
        across = np.linalg.norm(rel - along[:, None] * segment / length, axis=1)
        hidden.append(((across < 0.04) & (along > 0) & (along < length - 0.15)).any())
    return dict(score=-abs(np.mean(hidden) - CARRY_HIDDEN), hidden=float(np.mean(hidden)), yaw=yaw, shift=shift, move=move, spin3=spin3, cup=cup, boxes=boxes, tables=tables, grab=grab, release=release)


def carry_layout(m, d, things, parts, eye, rot):
    vertices, joints, chain, betas = amass_motion()
    palm = (joints[:, SMPLX_WRIST] + joints[:, SMPLX_MIDDLE]) / 2
    pose0 = mj_read(m, d, 0)[0]
    corners = np.concatenate(parts[0]) @ pose0[:3, :3].T + pose0[:3, 3]
    low, high = corners.min(0), corners.max(0)
    others = []
    for i in range(1, len(things)):
        pose = mj_read(m, d, i)[0]
        world = np.concatenate(parts[i]) @ pose[:3, :3].T + pose[:3, 3]
        others.append((world[:, :2].min(0), world[:, :2].max(0), world[:, 2].max()))
    hand = smplx_body()["label"] == len(SMPLX_GROUPS) - 1
    setup = dict(vertices=vertices, joints=joints, chain=chain, palm=palm, pelvis=joints[:, 0, :2].mean(0), grab=slowest_frame(palm, AMASS_GRAB), release=slowest_frame(palm, AMASS_RELEASE),
                 pose0=pose0, local=(corners - pose0[:3, 3]) @ pose0[:3, :3], centre=(low + high) / 2, others=others, sample=vertices[::3, ::CARRY_SAMPLE], eye=eye, rot=rot, hand_vertices=vertices[:, hand],
                 planes=hull_planes(parts[0]))
    setup["local_corners"] = np.array([[x, y, z] for x in (setup["local"][:, 0].min(), setup["local"][:, 0].max()) for y in (setup["local"][:, 1].min(), setup["local"][:, 1].max()) for z in (setup["local"][:, 2].min(), setup["local"][:, 2].max())])
    cup, relative, penetration, touching = cup_grip(setup)
    box = np.eye(4)
    box[:3, 3] = cup[:3, 3] + [0, 0, CUP_BOX_RISE]
    setup["carried"], setup["boxes"] = relative @ cup, relative @ box
    found = [x for x in (carry_candidate(setup, yaw, np.array([sx, sy])) for yaw in CARRY_YAWS for sx in CARRY_SHIFTS for sy in CARRY_SHIFTS) if x is not None]
    assert found, "no placement of the recording fits the room and the objects"
    best = max(found, key=lambda x: x["score"])
    quats = np.roll(Rotation.from_matrix(best["boxes"][:, :3, :3]).as_quat(), 1, axis=1)
    for f in range(1, len(quats)):
        quats[f] *= np.sign(quats[f] @ quats[f - 1])
    return dict(best, vertices=best["move"](vertices), joints=best["move"](joints), chain=np.einsum("ij,fkjl->fkil", best["spin3"], chain), hand=np.column_stack([best["boxes"][:, :3, 3], quats]), valid=len(found), rest=smplx_rest(betas), grip_penetration=penetration, grip_touching=touching)


def mesh_clear(points, eye, vertices, faces):
    spec = mj.MjSpec()
    spec.add_mesh(name="mesh", uservert=np.asarray(vertices, dtype=np.float64).ravel(), userface=np.asarray(faces, dtype=np.int32).ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname="mesh", contype=0, conaffinity=0)
    m = spec.compile()
    d = mj.MjData(m)
    mj.mj_kinematics(m, d)
    ray = points - eye
    dist = np.linalg.norm(ray, axis=1)
    geom, hit = np.zeros(len(points), dtype=np.int32), np.zeros(len(points))
    mj.mj_multiRay(m, d, eye, (ray / dist[:, None]).ravel(), None, 1, -1, geom, hit, None, len(points), 100.0)
    return (geom < 0) | (hit >= dist - SEEN_TOLERANCE)


def facing_contacts(m, d, hand, rows, ids):
    parts = {m.body(f"part{j}").id for j in range(len(PERSON_PARTS))}
    count = 0
    for f in range(FRAMES):
        mj_set_hand(m, d, hand, f, 0, rows)
        mj.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            pair = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            if pair & parts and any(b in ids and (ids[b] != 0 or f < HOLD_FROM) for b in pair):
                count += 1
    return count


def make_scene_mj(seed, models, home, cutoffs, held=False, truth="true", margin=0.0, camera_moves=False, person=False, long_clip=None):
    rng = np.random.default_rng(seed)
    floor_material = (rng.uniform(*FRICTION), rng.uniform(*BOUNCE))
    things = []
    for kind, (name, longest, volume) in models:
        mass, friction, bounce = rng.uniform(*DENSITY) * volume, rng.uniform(*FRICTION), rng.uniform(*BOUNCE)
        things.append(dict(name=name, kind=kind, longest=longest, volume=volume, mass=mass, friction=friction, bounce=bounce))
    parts = [pieces_for(t["name"], home, truth, rng) for t in things]
    sizes = smplx_body()["sizes"] if person == "smplx" else PERSON_SIZES if person else None
    m = mj_build(things, floor_material, parts, home, hand="held" if held else None, margin=margin, person=sizes)
    d = mj.MjData(m)
    for i in range(len(things)):
        mj_set_state(m, d, i, matrix([50 + 3 * i, 0, 2], [0, 0, 0, 1]), np.zeros(3), np.zeros(3))
    for kind in ("still", "thrown", "dropped"):
        for i, t in enumerate(things):
            if t["kind"] == kind:
                if kind == "still":
                    spot = lambda r: mj_resting_spot(r, np.concatenate(parts[i]))
                elif kind == "thrown":
                    spot = lambda r: mj_thrown_spot(r, np.concatenate(parts[i]))
                else:
                    spot = lambda r: mj_dropped_spot(r, np.concatenate(parts[i]), top_of(m, d, parts, 0))
                mj_place(m, d, i, spot, rng)
        if kind == "still":
            for _ in range(SETTLE):
                mj_step_frame(m, d)
            for i, t in enumerate(things):
                if t["kind"] == "still":
                    mj_set_state(m, d, i, mj_read(m, d, i)[0], np.zeros(3), np.zeros(3))
    for i, t in enumerate(things):
        if t["kind"] == "thrown":
            pose, _, _, com = mj_read(m, d, i)
            speed = np.array([*(rng.uniform(-1, 1, 2) - 1.2 * com[:2]), rng.uniform(0, 1)])
            axis = rng.normal(size=3)
            mj_set_state(m, d, i, pose, speed, axis / np.linalg.norm(axis) * rng.uniform(0, 15))
    mj.mj_forward(m, d)
    assert mj_deepest_overlap(m, d)[0] < MJ_START_OVERLAP, "bodies start overlapping"
    if camera_moves:
        eye, rot = camera_path(rng, PERSON_VIEW if person == "smplx" else OBJECT_VIEW)
    else:
        eye, target, rot = camera(rng)
    view = lambda f: (eye[f], rot[f]) if camera_moves else (eye, rot)
    for t in things:
        t["points"] = surface(t["name"], home, t["longest"], POINTS, rng)
    hand = grip = rows = None
    tables, grab, release = (), HOLD_FROM, HOLD_TO
    amass = person == "smplx" and long_clip == "carry"
    if amass:
        layout = carry_layout(m, d, things, parts, eye, rot)
        tables, grab, release = layout["tables"], layout["grab"], layout["release"]
        states = [mj_read(m, d, i)[0] for i in range(len(things))]
        m = mj_build(things, floor_material, parts, home, hand="held", margin=margin, person=sizes, tables=tables)
        d = mj.MjData(m)
        for i, pose in enumerate(states):
            mj_set_state(m, d, i, layout["cup"] if i == 0 else pose, np.zeros(3), np.zeros(3))
        mj.mj_forward(m, d)
        assert mj_deepest_overlap(m, d)[0] < MJ_START_OVERLAP, "bodies start overlapping"
        hand = layout["hand"]
    elif held:
        hand = hand_path(long_clip or HELD_VARIANTS[seed % len(HELD_VARIANTS)], rng, [mj_read(m, d, i)[0] for i in range(2)], parts, np.mean(eye.reshape(-1, 3), 0))
    rest = None
    if amass:
        rest = layout["rest"]
        contacts, facing = 0, 0.0
        palm = (layout["joints"][:, SMPLX_WRIST] + layout["joints"][:, SMPLX_MIDDLE]) / 2 - hand[:, :3]
        rows, arm_gap, person_points, person_tracks, person_mesh, person_fit, skeleton = smplx_person_rows(layout["vertices"], layout["joints"], layout["chain"], hand, np.linalg.norm(palm - palm.mean(0), axis=1), rng)
        faces = smplx_body()["faces"]
        m.geom_group[np.isin(m.geom_bodyid, [m.body(f"part{j}").id for j in range(len(sizes))])] = PERSON_GROUP
    elif person:
        ids = {mj_address(m, i)[0]: i for i in range(len(things))}
        toward = np.mean(eye.reshape(-1, 3), 0)[:2] - hand[HOLD_FROM, :2]
        base = facing_profile(hand) if long_clip else np.arctan2(toward[1], toward[0])
        probe = mj_build(things, floor_material, parts, home, hand="held", margin=margin, person=PERSON_SIZES) if person == "smplx" else m
        probe_data = mj.MjData(probe) if person == "smplx" else d
        probe_data.qpos[:] = d.qpos
        tried = [(facing_contacts(probe, probe_data, hand, person_rows(hand, base + turn)[0], ids), base + turn) for turn in FACINGS]
        contacts, facing = min(tried, key=lambda x: x[0])
        if person == "smplx":
            rows, arm_gap, person_points, person_tracks, person_mesh, person_fit, skeleton = smplx_person(hand, facing, rng)
            faces = smplx_body()["faces"]
            if long_clip == "wearer":
                faces = faces[smplx_body()["label"][faces[:, 0]] != SMPLX_HEAD]
                eye, rot = wearer_camera(skeleton[:FRAMES, 15, :3, 3], facing[:FRAMES], hand)
            if long_clip:
                hand = hand_on_wrist(skeleton, hand)
            m.geom_group[np.isin(m.geom_bodyid, [m.body(f"part{j}").id for j in range(len(sizes))])] = PERSON_GROUP
        else:
            rows, arm_gap = person_rows(hand, facing)
            person_points = person_surface(rng, person_matrices(rows[:FRAMES], hand[:FRAMES]))
    if person:
        person_seen = np.zeros((FRAMES, sum(len(x) for x in person_points)), dtype=bool)
        mj_set_hand(m, d, hand, 0, 0, rows)
        mj.mj_forward(m, d)
    poses = np.zeros((FRAMES, len(things), 4, 4))
    speed = np.zeros((FRAMES, len(things), 3))
    spin = np.zeros((FRAMES, len(things), 3))
    heights = np.zeros((FRAMES, len(things)))
    touch = np.zeros((FRAMES, len(things)), dtype=bool)
    seen = np.zeros((FRAMES, len(things) * POINTS), dtype=bool)
    query = mj_empty_query(len(things) * POINTS)
    ids = {mj_address(m, i)[0]: i for i in range(len(things))}
    snapshots, overlap = {}, {}
    for f in range(FRAMES):
        for i in range(len(things)):
            poses[f, i], speed[f, i], spin[f, i], com = mj_read(m, d, i)
            heights[f, i] = com[2]
        if held:
            mj_set_hand(m, d, hand, f, 0, rows)
            mj.mj_forward(m, d)
        mj.mj_kinematics(m, d)
        world = points_world(dict(things=things), poses[f:f + 1])[0]
        seen[f] = mj_visible(m, d, world, *view(f)) if person != "smplx" else smplx_visible(m, d, world, *view(f), person_mesh[f], faces)
        mj_query(m, d, f, world, seen[f], *view(f), poses[f], ids, query)
        if person == "smplx":
            person_seen[f] = smplx_visible(m, d, person_tracks[f], *view(f), person_mesh[f], faces)
        elif person:
            person_seen[f] = mj_visible(m, d, person_world(person_points, person_matrices(rows[f:f + 1], hand[f:f + 1]))[0], *view(f))
        if f in cutoffs:
            overlap[f] = mj_deepest_overlap(m, d)[0]
            snapshots[f] = mj.MjData(m)
            mj.mj_copyState(m, d, snapshots[f], mj.mjtState.mjSTATE_INTEGRATION)
        if held:
            made = mj_hold(m, d, dict(hand=hand, grab=grab, release=release), f, -1, False)
            grip = made if made is not None else grip
        for sub in range(MJ_SUBSTEPS):
            if held:
                mj_set_hand(m, d, hand, f, sub, rows)
            mj.mj_step(m, d)
            for c in d.contact[:d.ncon]:
                for g in (c.geom1, c.geom2):
                    if m.geom_bodyid[g] in ids:
                        touch[f, ids[m.geom_bodyid[g]]] = True
    ipos = np.array([mj_inertial(fetch(t["name"], home), t["mass"])[0] for t in things])
    scene = dict(things=things, floor=floor_material, poses=poses, speed=speed, spin=spin, heights=heights, eye=eye, rot=rot, snapshots=snapshots, overlap=overlap, touch=touch, seen=seen, query=query, ipos=ipos, hand=hand, grip=grip, person=rows, person_sizes=sizes, tables=tables, grab=grab, release=release, rest=rest)
    if person:
        scene.update(person_points=person_points, person_seen=person_seen, person_contacts=contacts, arm_gap=arm_gap, facing=facing)
    if person == "smplx":
        scene.update(person_tracks=person_tracks, person_mesh=person_mesh, person_faces=faces, person_labels=smplx_body()["label"], person_fit=person_fit, skeleton=skeleton, long_clip=long_clip)
    return scene


def person_world(points, matrices):
    return np.concatenate([points[j] @ matrices[:, j, :3, :3].transpose(0, 2, 1) + matrices[:, j, None, :3, 3] for j in range(len(points))], 1)


def mj_visible(m, d, world, eye, rot, groups=None):
    cam = to_cam(world, eye, rot)
    uv = pixels(cam)
    out = (cam[:, 2] > NEAR) & (uv >= 0).all(1) & (uv < SIZE).all(1)
    geom = np.zeros(1, dtype=np.int32)
    for p in np.flatnonzero(out):
        dist = np.linalg.norm(world[p] - eye)
        hit = mj.mj_ray(m, d, eye, (world[p] - eye) / dist, groups, 1, -1, geom)
        out[p] = geom[0] == -1 or hit >= dist - SEEN_TOLERANCE
    return out


def smplx_visible(m, d, world, eye, rot, vertices, faces):
    out = mj_visible(m, d, world, eye, rot, np.array([g != PERSON_GROUP for g in range(6)], dtype=np.uint8))
    out[out] = mesh_clear(world[out], eye, vertices, faces)
    return out


QUERY_KINDS = ("tracked_point", "pixel", "pixel_own_body", "exact")


def mj_empty_query(count):
    return {kind: dict(frame=np.full(count, -1), body=np.full(count, MISS), local=np.zeros((count, 3)), world=np.zeros((count, 3))) for kind in QUERY_KINDS}


def mj_cast(m, d, eye, ray, only_body=None):
    geom = np.zeros(1, dtype=np.int32)
    if only_body is None:
        hit = mj.mj_ray(m, d, eye, ray, None, 1, -1, geom)
    else:
        groups = m.geom_group.copy()
        m.geom_group[:] = np.where(m.geom_bodyid == only_body, 3, 0)
        hit = mj.mj_ray(m, d, eye, ray, np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8), 1, -1, geom)
        m.geom_group[:] = groups
    return (hit, int(m.geom_bodyid[geom[0]])) if geom[0] != -1 else (None, None)


def mj_query(m, d, f, world, seen, eye, rot, poses, ids, query):
    uv = pixels(to_cam(world, eye, rot))
    bodies = {i: b for b, i in ids.items()}
    for p in np.flatnonzero(seen & (query["pixel"]["frame"] < 0)):
        owner = p // POINTS
        pixel = rot.T @ np.array([*((np.floor(uv[p]) + 0.5 - SIZE / 2) / FOCAL), 1.0])
        rays = {"pixel": [(pixel, None)], "pixel_own_body": [(rot.T @ np.array([*((np.floor(uv[p]) + 0.5 + shift - SIZE / 2) / FOCAL), 1.0]), bodies[owner]) for shift in FOOTPRINT], "exact": [(world[p] - eye, None)]}
        q = query["tracked_point"]
        q["frame"][p], q["body"][p], q["world"][p] = f, owner, world[p]
        q["local"][p] = poses[owner][:3, :3].T @ (world[p] - poses[owner][:3, 3])
        for kind, attempts in rays.items():
            for ray, only in attempts:
                ray = ray / np.linalg.norm(ray)
                hit, body = mj_cast(m, d, eye, ray, only)
                if hit is not None:
                    break
            q = query[kind]
            q["frame"][p] = f
            if hit is None:
                continue
            q["world"][p] = eye + hit * ray
            q["body"][p] = ids.get(body, FLOOR)
            q["local"][p] = q["world"][p] if body not in ids else poses[ids[body]][:3, :3].T @ (q["world"][p] - poses[ids[body]][:3, 3])


NOISE_PREFIX = "pose_speed_spin_noise_"


def noise_metres(rung):
    return float(rung[len(NOISE_PREFIX):].split("_")[0]) / 1000


def mj_shape(rung, name, home, rng, truth="true"):
    if rung.startswith(NOISE_PREFIX):
        return moved_parts(pieces_for(name, home, truth, rng), noise_metres(rung), rng)
    if rung == "pose_speed_spin_shape_moved_1mm":
        return moved_parts(pieces_for(name, home, truth, rng), 0.001, rng)
    if rung == "pose_speed_spin_shape_one_hull":
        return pieces_for(name, home, "hull", rng)
    if rung.startswith(PATH_PREFIX):
        return pieces_for(name, home, rung[len(PATH_PREFIX):], rng)
    return pieces_for(name, home, truth, rng)


def replay_mj(scene, k, rung, home, rng, state=None, pieces=None, truth="true", margin=0.0):
    hand_kind = None if scene["hand"] is None else {"hand_as_free_body": "free", "hand_path": "mocap"}.get(rung, "held")
    person = scene.get("person")
    m = mj_build(scene["things"], scene["floor"], pieces or [mj_shape(rung, t["name"], home, rng, truth) for t in scene["things"]], home, hand=hand_kind, margin=margin, person=None if person is None else scene["person_sizes"], tables=scene.get("tables", ()))
    d = mj.MjData(m)
    path = None if hand_kind in (None, "free") else scene["hand"]
    lifted = False
    if hand_kind == "free":
        mj_set_free_hand(m, d, scene["hand"], k)
    if path is not None:
        mj_set_hand(m, d, path, k, 0, person)
    if rung == "ceiling_copy_state":
        mj.mj_copyState(m, scene["snapshots"][k], d, mj.mjtState.mjSTATE_INTEGRATION)
    else:
        if rung.startswith("qpos_qvel"):
            d.qpos[:], d.qvel[:] = scene["snapshots"][k].qpos, scene["snapshots"][k].qvel
        else:
            poses_k, speed_k, spin_k = state or (scene["poses"][k], scene["speed"][k], scene["spin"][k])
            for i in range(len(scene["things"])):
                pose = poses_k[i].copy()
                speed, spin = speed_k[i], spin_k[i]
                if rung == "pose_speed_spin_nudged_0.1mm":
                    pose[:3, 3] += rng.normal(0, 1e-4, 3)
                if rung.startswith(NOISE_PREFIX):
                    level = noise_metres(rung)
                    angle = level / scene["things"][i]["longest"]
                    pose[:3, 3] += rng.normal(0, level, 3)
                    pose[:3, :3] = Rotation.from_rotvec(rng.normal(0, angle, 3)).as_matrix() @ pose[:3, :3]
                    speed = speed + rng.normal(0, level / 0.1, 3)
                    spin = spin + rng.normal(0, angle / 0.1, 3)
                mj_set_state(m, d, i, pose, speed, spin)
            lifted = mj_lift_overlaps(m, d, scene["overlap"][k])
        if rung.endswith("_qacc"):
            d.qacc_warmstart[:] = scene["snapshots"][k].qacc_warmstart
    out = np.zeros((FRAMES - k - 1, len(scene["things"]), 4, 4))
    for f in range(FRAMES - k - 1):
        if hand_kind == "held":
            mj_hold(m, d, scene, k + f, k, rung in ("hand_path_held_by_stored_grip", "ceiling_copy_state"))
        mj_step_frame(m, d, path, k + f, person)
        out[f] = np.stack([mj_read(m, d, i)[0] for i in range(len(scene["things"]))])
    return out, lifted


def rigid_fit(body_points, world_points):
    a, b = body_points.mean(0), world_points.mean(0)
    u, sv, vt = np.linalg.svd((body_points - a).T @ (world_points - b))
    assert sv[1] > 1e-9, "points on a line"
    rot = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = b - rot @ a
    return pose


def fit_poses(scene, upto, tracks):
    out = np.zeros((upto + 1, len(scene["things"]), 4, 4))
    blind = 0
    for f in range(upto + 1):
        for i, t in enumerate(scene["things"]):
            use = scene["seen"][f, i * POINTS:(i + 1) * POINTS]
            if use.sum() < 3 or np.linalg.svd(t["points"][use] - t["points"][use].mean(0))[1][1] < 1e-6:
                use = np.ones(POINTS, dtype=bool)
                blind += 1
            out[f, i] = rigid_fit(t["points"][use], tracks[f, i * POINTS:(i + 1) * POINTS][use])
    return out, blind


def com_track(poses, ipos):
    return poses[..., :3, 3] + np.einsum("...ij,...j->...i", poses[..., :3, :3], ipos)


def turn(a, b):
    return Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()


def speed_backward(poses, ipos, k, order):
    com = com_track(poses, ipos)
    speed, spin = np.zeros((2, len(ipos), 3))
    for i in range(len(ipos)):
        if order == 1:
            speed[i] = (com[k, i] - com[k - 1, i]) * FPS
            spin[i] = turn(poses[k - 1, i], poses[k, i]) * FPS
        else:
            speed[i] = (3 * com[k, i] - 4 * com[k - 1, i] + com[k - 2, i]) / 2 * FPS
            spin[i] = (1.5 * turn(poses[k - 1, i], poses[k, i]) - 0.5 * turn(poses[k - 2, i], poses[k - 1, i])) * FPS
    return speed, spin


def at_rest(com, poses, i, n, k):
    window = slice(k - n + 1, k + 1)
    turned = max(np.linalg.norm(turn(poses[k, i], poses[f, i])) for f in range(window.start, k))
    return np.abs(com[window, i] - com[k, i]).max() < REST_TOLERANCE and turned < REST_TOLERANCE / 0.05


def speed_gravity_aware(poses, ipos, k):
    com = com_track(poses, ipos)
    speed, spin = speed_backward(poses, ipos, k, 2)
    flying = np.zeros(len(ipos), dtype=bool)
    for i in range(len(ipos)):
        if at_rest(com, poses, i, FIT_WINDOWS[-1], k):
            speed[i] = spin[i] = 0.0
            continue
        for n in FIT_WINDOWS:
            if k - n + 1 < 0:
                continue
            t = np.arange(-n + 1, 1) / FPS
            moved = com[k - n + 1:k + 1, i] - com[k, i] - 0.5 * GRAVITY * t[:, None] ** 2
            v = (t[:, None] * moved).sum(0) / (t ** 2).sum()
            if np.sqrt(((moved - t[:, None] * v) ** 2).sum(1).mean()) < FLIGHT_TOLERANCE:
                turns = np.array([turn(poses[f - 1, i], poses[f, i]) * FPS for f in range(k - n + 2, k + 1)])
                mid = (np.arange(-n + 2, 1) - 0.5) / FPS
                speed[i] = v
                spin[i] = np.polyfit(mid, turns, 1)[1] if len(mid) > 1 else turns[0]
                flying[i] = True
                break
    return speed, spin, flying


def engine_state(scene, poses, k, home, frames=ENGINE_FRAMES, only_moving=True):
    count = len(scene["things"])
    com = com_track(poses, scene["ipos"])
    parts = [mj_parts(fetch(t["name"], home), 0.0, None) for t in scene["things"]]
    m = mj_build(scene["things"], scene["floor"], parts, home)
    d = mj.MjData(m)
    points = [t["points"][:ENGINE_POINTS] for t in scene["things"]]
    speed, spin, _ = speed_gravity_aware(poses, scene["ipos"], k - frames)
    worst = 0.0
    for f in range(k - frames + 1, k + 1):
        free = np.flatnonzero([not at_rest(com, poses, i, 2, f) for i in range(count)]) if only_moving else np.arange(count)
        target = np.array([points[i] @ poses[f, i, :3, :3].T + poses[f, i, :3, 3] for i in range(count)])

        def play(x):
            mj.mj_resetData(m, d)
            v, w = speed.copy(), spin.copy()
            v[free], w[free] = x[:len(free) * 3].reshape(-1, 3), x[len(free) * 3:].reshape(-1, 3)
            for i in range(count):
                mj_set_state(m, d, i, poses[f - 1, i], v[i], w[i])
            mj_step_frame(m, d)
            return np.array([points[i] @ mj_read(m, d, i)[0][:3, :3].T + mj_read(m, d, i)[0][:3, 3] for i in range(count)])

        x = np.concatenate([speed[free].ravel(), spin[free].ravel()])
        if len(free):
            weight = np.concatenate([np.full(len(free) * 3, PRIOR_SPEED), np.full(len(free) * 3, PRIOR_SPIN)])
            fit = least_squares(lambda y: np.concatenate([1e3 * (play(y) - target).ravel(), weight * (y - x)]), x, diff_step=1e-3, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=50)
            x = fit.x
            worst = max(worst, float(np.abs(fit.fun[:target.size]).max() / 1e3))
        play(x)
        for i in range(count):
            _, speed[i], spin[i], _ = mj_read(m, d, i)
    return speed, spin, worst


FIT_RUNGS = ("true_state", "fit_pose_true_speed", "fit_second_order", "fit_engine", "fit_engine_2_frames", "fit_engine_1_frame", "fit_engine_all_bodies", "fit_engine_true_speed_after_contact")


def moving_in_contact(scene, k):
    moving = (np.linalg.norm(scene["speed"][k], axis=1) > 0.05) | (np.linalg.norm(scene["spin"][k], axis=1) > 0.1)
    return moving & scene["touch"][k - CONTACT_LOOKBACK:k].any(0)


def fit_state(scene, k, rung, home, poses):
    if rung == "true_state":
        return scene["poses"][k], scene["speed"][k], scene["spin"][k]
    if rung == "fit_pose_true_speed":
        return poses[k], scene["speed"][k], scene["spin"][k]
    if rung == "fit_backward":
        return (poses[k], *speed_backward(poses, scene["ipos"], k, 1))
    if rung == "fit_second_order":
        return (poses[k], *speed_backward(poses, scene["ipos"], k, 2))
    if rung == "fit_gravity_aware":
        return (poses[k], *speed_gravity_aware(poses, scene["ipos"], k)[:2])
    if rung in ("fit_engine", "fit_engine_all_bodies"):
        return (poses[k], *engine_state(scene, poses, k, home, only_moving=rung == "fit_engine")[:2])
    if rung in ("fit_engine_2_frames", "fit_engine_1_frame"):
        return (poses[k], *engine_state(scene, poses, k, home, frames=int(rung.split("_")[-2]))[:2])
    speed, spin = engine_state(scene, poses, k, home)[:2]
    after_contact = moving_in_contact(scene, k)
    return poses[k], np.where(after_contact[:, None], scene["speed"][k], speed), np.where(after_contact[:, None], scene["spin"][k], spin)


def pose_error(poses, truth, scene):
    return max(np.abs(t["points"] @ (poses[:, i, :3, :3] - truth[:, i, :3, :3]).transpose(0, 2, 1) + (poses[:, i, :3, 3] - truth[:, i, :3, 3])[:, None]).max() for i, t in enumerate(scene["things"]))


def velocity_errors(scene, k, speed, spin):
    rows = []
    for i in range(len(scene["things"])):
        rows.append(dict(speed=float(np.linalg.norm(speed[i] - scene["speed"][k, i])), spin=float(np.linalg.norm(spin[i] - scene["spin"][k, i])),
                         moving=bool(np.linalg.norm(scene["speed"][k, i]) > 0.05 or np.linalg.norm(scene["spin"][k, i]) > 0.1), free=not bool(scene["touch"][k - 3:k, i].any())))
    return rows


def readout_tracks(scene, kind):
    query = scene["query"][kind]
    pred = np.zeros_like(points_world(scene, scene["poses"]))
    for p in range(pred.shape[1]):
        body = query["body"][p]
        if body == MISS:
            pred[:, p] = scene["eye"]
        elif body == FLOOR:
            pred[:, p] = query["world"][p]
        else:
            pred[:, p] = scene["poses"][:, body, :3, :3] @ query["local"][p] + scene["poses"][:, body, :3, 3]
    return pred


def readout_scores(scene, tracks):
    moving = moving_points(tracks, scene).numpy()
    frames = np.arange(FRAMES)[:, None]
    seen = scene["seen"]
    out = {}
    for kind in QUERY_KINDS:
        query = scene["query"][kind]
        queried = scene["query"][kind]["frame"] >= 0
        after = frames > query["frame"][None]
        pred = readout_tracks(scene, kind)
        masks = {"static_seen": seen & after & ~moving & queried, "moving_seen": seen & after & moving & queried, "moving_hidden": ~seen & after & moving & queried, "moving_future": (frames > max(CUTOFFS_FUTURE)) & after & moving & queried}
        out[kind] = {name: apd(pred, tracks, scene, mask) for name, mask in masks.items()}
        owner = np.arange(len(queried)) // POINTS
        out[kind]["wrong_body"] = [int(((query["body"] != owner) & (query["body"] != MISS) & queried).sum()), int((query["body"] == MISS)[queried].sum()), int(queried.sum())]
        out[kind]["wrong_body_moving"] = [int(((query["body"] != owner) & queried & moving).sum()), int((queried & moving).sum())]
        out[kind]["gap_mm"] = (1000 * np.linalg.norm(query["world"] - tracks[query["frame"].clip(0), np.arange(len(queried))], axis=1)[queried & (query["body"] != MISS)]).tolist()
    return out


def run_scene_fit(seed, models, home, cutoffs):
    scene = make_scene_mj(seed, models, home, cutoffs)
    tracks = points_world(scene, scene["poses"])
    poses, blind = fit_poses(scene, max(cutoffs), tracks)
    result = {"blind": blind, "bodies": len(scene["things"]), "pose_error": float(pose_error(poses, scene["poses"][:len(poses)], scene))}
    for k in cutoffs:
        truth = tracks[k:]
        result[k] = {"contact_lately": bool(moving_in_contact(scene, k).any())}
        for rung in FIT_RUNGS:
            start = time.time()
            state = fit_state(scene, k, rung, home, poses)
            replayed, lifted = replay_mj(scene, k, "pose_speed_spin", home, np.random.default_rng([seed, k]), state)
            pred = np.concatenate([truth[:1], points_world(scene, replayed)])
            result[k][rung] = scores(pred, truth, scene, k)
            result[k][rung]["velocity"] = velocity_errors(scene, k, state[1], state[2])
            result[k][rung]["seconds"] = time.time() - start
    result["readout"] = readout_scores(scene, tracks)
    return seed, result


CHAIN_SHAPES = ("true", PATHS[128])
CHAIN_MASKS = ("static_seen", "moving_seen", "moving_hidden", "moving_future")


def chain_world(scene, fitted, k, pieces):
    things = [dict(name=t["name"], mass=t["mass"], friction=t["friction"], bounce=t["bounce"]) for t in scene["things"]]
    return dict(things=things, floor=scene["floor"], pieces=pieces, poses=fitted[k], speed=scene["speed"][k], spin=scene["spin"][k], hand=scene["hand"], grip=scene["grip"], person=scene.get("person"), person_sizes=scene.get("person_sizes"),
                tables=scene.get("tables", ()), grab=scene["grab"], release=scene["release"], held=dict(body=0, holder="hand", start=scene["grab"], end=scene["release"]), overlap={k: np.inf})


def play_world(world, k, home):
    return replay_mj(world, k, "hand_path_held_by_stored_grip", home, None, (world["poses"], world["speed"], world["spin"]), world["pieces"])


def chain_tracks(scene, poses):
    query = scene["query"]["tracked_point"]
    local = query["local"].copy()
    for p in np.flatnonzero(query["frame"] >= 0):
        pose = poses[query["frame"][p], query["body"][p]]
        local[p] = pose[:3, :3].T @ (query["world"][p] - pose[:3, 3])
    tracked = dict(scene["query"], tracked_point=dict(query, local=local))
    return readout_tracks(dict(scene, poses=poses, query=tracked), "tracked_point")


def chain_scores(scene, pred, truth_all, k):
    frame = scene["query"]["tracked_point"]["frame"]
    queried = frame >= 0
    moving = moving_points(truth_all, scene).numpy()
    frames = np.arange(FRAMES)[:, None]
    after = (frames > frame[None]) & queried
    masks = {"static_seen": scene["seen"] & after & ~moving, "moving_seen": scene["seen"] & after & moving,
             "moving_hidden": ~scene["seen"] & after & moving & (frames <= k), "moving_future": after & moving & (frames > k)}
    return {name: apd(pred, truth_all, scene, mask) for name, mask in masks.items()}


def run_scene_chain(seed, models, home, cutoffs):
    scene = make_scene_mj(seed, models, home, cutoffs, True)
    truth_all = points_world(scene, scene["poses"])
    fitted, _ = fit_poses(scene, max(cutoffs), truth_all)
    blind = np.array([[scene["seen"][f, i * POINTS:(i + 1) * POINTS].sum() < 3 for i in range(len(scene["things"]))] for f in range(FRAMES)])
    shapes = {which: [pieces_for(t["name"], home, which, None) for t in scene["things"]] for which in CHAIN_SHAPES}
    result = {"bodies": len(scene["things"])}
    for k in cutoffs:
        result[k] = dict(fit_error=float(pose_error(fitted[:k + 1], scene["poses"][:k + 1], scene)), blind_now=int(blind[k].sum()), blind=int(sum(blind[f, i] for f in range(k + 1) for i in range(len(scene["things"])))), blind_moving=int(sum(blind[f, i] and np.linalg.norm(scene["speed"][f, i]) > 1e-3 for f in range(k + 1) for i in range(len(scene["things"])))))
        for which, pieces in shapes.items():
            start = time.time()
            world = chain_world(scene, fitted, k, pieces)
            replayed, lifted = play_world(world, k, home)
            poses = np.concatenate([fitted[:k + 1], replayed])
            pred = chain_tracks(scene, poses)
            truth = truth_all[k:]
            result[k][which] = dict(chain_scores(scene, pred, truth_all, k), lifted=float(lifted), future=scores(np.concatenate([truth[:1], points_world(scene, replayed)]), truth, scene, k)["all"],
                                    play_error_mm=float(1000 * pose_error(replayed, scene["poses"][k + 1:], scene)), seconds=time.time() - start)
    return seed, result


CLIPS = {"carry": 2, "drop": 1, "still": 4}


def clip_scene(name, home, catalog, body="mannequin"):
    seed = CLIPS[name]
    models = held_models(seed, catalog)
    if name == "drop":
        models = models[:4] + [("dropped", models[4][1])]
    if name == "still":
        models = models[:4]
    scene = make_scene_mj(seed, models, home, CLIP_CUTOFFS, held=name == "carry", camera_moves=True, person=body if name == "carry" else False)
    return dict(scene, name=name, seed=seed)


def clip_tracks(scene):
    objects = points_world(scene, scene["poses"])
    owner = np.repeat(np.arange(len(scene["things"])), POINTS)
    if scene["person"] is None:
        return objects, scene["seen"], owner, np.zeros(len(owner), bool), None
    parts = person_matrices(scene["person"][:FRAMES], scene["hand"][:FRAMES])
    people = scene["person_tracks"] if "person_tracks" in scene else person_world(scene["person_points"], parts)
    part_owner = np.repeat(np.arange(len(scene["person_points"])), [len(x) for x in scene["person_points"]])
    return np.concatenate([objects, people], 1), np.concatenate([scene["seen"], scene["person_seen"]], 1), np.concatenate([owner, part_owner]), np.r_[np.zeros(len(owner), bool), np.ones(len(part_owner), bool)], parts


def clip_render_check(scene, render, tracks, seen, owner, on_person):
    depth, seg = render["depth"], render["seg"]
    gaps, agree = [], []
    for f in range(FRAMES):
        for p in np.flatnonzero(seen[f]):
            u, v = np.floor(pixels(to_cam(tracks[f, p], scene["eye"][f], scene["rot"][f])) * RENDER_SIZE / SIZE).astype(int).clip(0, RENDER_SIZE - 1)
            gaps.append(depth[f, v, u] - np.linalg.norm(tracks[f, p] - scene["eye"][f]))
            agree.append(seg[f, v, u] == (100 + owner[p] if on_person[p] else owner[p] + 1))
    gaps = np.abs(np.array(gaps))
    return dict(depth_gap_mm_median=float(1000 * np.median(gaps)), depth_gap_mm_90=float(1000 * np.percentile(gaps, 90)), within_1cm=float((gaps < 0.01).mean()), segment_agrees=float(np.mean(agree)), checked=len(gaps))


def clip_readout(scene, world, poses, parts, tracks, seen, owner, on_person, k, home, depth=None, surfaces=None):
    m = mj_build(world["things"], world["floor"], world["pieces"], home, hand=None if scene["hand"] is None else "held", person=None if scene["person"] is None else scene["person_sizes"], surfaces=surfaces, tables=scene.get("tables", ()))
    d = mj.MjData(m)
    bodies = {mj_address(m, i)[0]: (False, i) for i in range(len(world["things"]))}
    groups = None
    if surfaces is not None:
        m.geom_group[np.isin(m.geom_bodyid, list(bodies)) & (m.geom_group != SURFACE_GROUP)] = PIECE_GROUP
        groups = np.array([g != PIECE_GROUP for g in range(6)], dtype=np.uint8)
    geom = np.zeros(1, dtype=np.int32)
    from_depth = 0
    if scene["person"] is not None:
        bodies.update({m.body(f"part{j}").id: (True, j) for j in range(len(PERSON_PARTS))})
        bodies[m.body("hand").id] = (True, len(PERSON_PARTS))
    first = np.where(seen[:k + 1].any(0), seen[:k + 1].argmax(0), -1)
    pred = np.repeat(scene["eye"][:, None], tracks.shape[1], 1).copy()
    wrong, missed = 0, 0
    for q in np.unique(first[first >= 0]):
        for i in range(len(world["things"])):
            mj_set_state(m, d, i, poses[q, i], np.zeros(3), np.zeros(3))
        if scene["hand"] is not None:
            mj_set_hand(m, d, scene["hand"], q, 0, scene["person"])
        mj.mj_forward(m, d)
        for p in np.flatnonzero(first == q):
            u, v = pixels(to_cam(tracks[q, p], scene["eye"][q], scene["rot"][q]))
            ray = scene["rot"][q].T @ np.array([(u - SIZE / 2) / FOCAL, (v - SIZE / 2) / FOCAL, 1.0])
            ray /= np.linalg.norm(ray)
            hit = mj.mj_ray(m, d, scene["eye"][q], ray, groups, 1, -1, geom)
            if geom[0] == -1:
                missed += 1
                continue
            body = int(m.geom_bodyid[geom[0]])
            if depth is not None and body in bodies:
                person, i = bodies[body]
                pixel = (q, *np.floor(np.array([v, u]) * RENDER_SIZE / SIZE).astype(int).clip(0, RENDER_SIZE - 1))
                if depth[1][pixel] == (100 + i if person else i + 1):
                    hit = depth[0][pixel]
                    from_depth += 1
            point = scene["eye"][q] + hit * ray
            if body not in bodies:
                wrong += 1
                pred[:, p] = point
                continue
            person, i = bodies[body]
            wrong += (person, i) != (bool(on_person[p]), int(owner[p]))
            carrier = parts[:, i] if person else poses[:, i]
            local = carrier[q, :3, :3].T @ (point - carrier[q, :3, 3])
            pred[:, p] = carrier[:, :3, :3] @ local + carrier[:, :3, 3]
    return pred, dict(queried=int((first >= 0).sum()), wrong_body=wrong, missed=missed, from_depth=from_depth)


def clip_scores(scene, pred, tracks, seen, k, columns):
    cam = np.einsum("fij,fnj->fni", scene["rot"], tracks - scene["eye"][:, None])
    to0 = lambda x: (x - scene["eye"][0]) @ scene["rot"][0].T
    world0, pred0 = to0(tracks), to0(pred)
    static = np.linalg.norm(world0 - np.median(world0, 0), axis=-1).max(0) < harness_score.STATIC_M
    given = (np.arange(FRAMES) <= k)[:, None]
    queried = seen[:k + 1].any(0) & columns
    reach = np.where(seen & given, cam[..., 2], np.linalg.norm(cam, axis=-1))
    truth = SimpleNamespace(intrinsics=intrinsics(FRAMES)[0].numpy(), size=(SIZE, SIZE))
    masks = {f"{group}{when}": chosen & queried & frames for group, chosen in (("", True), ("moving_", ~static)) for when, frames in (("seen", seen & given), ("hidden", ~seen & given), ("future", ~given))}
    return {n: harness_score.apd(pred0, world0, mask, reach, truth) for n, mask in masks.items()} | {f"{n}_n": int(mask.sum()) for n, mask in masks.items()}


def clip_moving_bodies(scene):
    com = com_track(scene["poses"], scene["ipos"])
    return [i for i in range(len(scene["things"])) if np.linalg.norm(com[:, i] - com[0, i], axis=1).max() > harness_score.STATIC_M]


def clip_correct(scene, fitted, k, home, pieces, tracks, seen, seed):
    bodies = clip_moving_bodies(scene)
    if not bodies:
        return None, None
    truth = np.concatenate([[1.0, scene["things"][i]["friction"], scene["things"][i]["bounce"], *np.zeros(6)] for i in bodies])
    rng = np.random.default_rng([seed, k, 7])
    guess = np.concatenate([[rng.uniform(0.7, 1.3), *(truth[9 * j + 1:9 * j + 3] + rng.uniform(-0.2, 0.2, 2)), *rng.uniform(-0.1, 0.1, 3), *rng.uniform(-1, 1, 3)] for j in range(len(bodies))])
    low, high = np.tile(CORRECTION_LOW, len(bodies)), np.tile(CORRECTION_HIGH, len(bodies))
    guess = np.clip(guess, low, high)
    scale = np.tile(CORRECTION_RANGE, len(bodies))
    scale[0::9] = CORRECTION_RANGE[0] * guess[0::9]
    values_of = lambda z: np.clip(guess + np.clip(z, -CORRECTION_BOX, CORRECTION_BOX) * scale, low, high)
    base = chain_world(scene, fitted, 0, pieces)
    base["overlap"] = {0: np.inf}
    count = len(scene["things"]) * POINTS
    mask = seen[:k + 1, :count] & np.isin(np.arange(count) // POINTS, bodies)[None]

    def play(values):
        things = [dict(t) for t in base["things"]]
        speed, spin = base["speed"].copy(), base["spin"].copy()
        for j, i in enumerate(bodies):
            v = values[9 * j:9 * j + 9]
            things[i].update(mass=scene["things"][i]["mass"] * v[0], friction=v[1], bounce=v[2])
            speed[i] = speed[i] + v[3:6]
            spin[i] = spin[i] + v[6:9]
        return np.concatenate([fitted[:1], play_world(dict(base, things=things, speed=speed, spin=spin), 0, home)[0]])

    tried = []

    def evaluate(z):
        gap = np.linalg.norm(points_world(scene, play(values_of(z))[:k + 1]) - tracks[:k + 1, :count], axis=-1)
        tried.append((float(gap[mask].mean()) if mask.any() else 0.0, z.copy()))
        return tried[-1][0]

    correction_rounds(evaluate, len(truth), [seed, k, 11])
    best_fit, best_z = min(tried, key=lambda t: t[0])
    best = values_of(best_z)
    return play(best), dict(fit_mm=1000 * best_fit, start_fit_mm=1000 * tried[0][0], plays=len(tried), **correction_errors(best, truth))


def clip_step2_text(scene, fitted, k):
    count = len(scene["things"])
    com = com_track(fitted, scene["ipos"])
    lines = [f"Final Output of Step 2 (frames 0 to {k}), clip {scene['name']}",
             f"  bodies         {count} objects" + ("" if scene["person"] is None else f" + a person of {len(PERSON_PARTS) + 1} parts"),
             f"    points       {POINTS} per object" + ("" if scene["person"] is None else f", {PERSON_POINTS} per person part")]
    for i, t in enumerate(scene["things"]):
        lines.append(f"    body {i} {t['name'][:34]:34} mass {t['mass']:.3f} kg  friction {t['friction']:.2f}  bounciness {t['bounce']:.2f}  static {'no' if i in clip_moving_bodies(scene) else 'yes'}")
        lines.append(f"      motion frame {k}: position {np.round(com[k, i], 3).tolist()} m  rotation {np.round(Rotation.from_matrix(fitted[k, i, :3, :3]).as_quat(), 2).tolist()}  speed {np.round(scene['speed'][k, i], 2).tolist()} m/s  spin {np.round(scene['spin'][k, i], 2).tolist()} rad/s")
    if scene["person"] is not None:
        parts = person_matrices(scene["person"][:FRAMES], scene["hand"][:FRAMES])
        lines.append(f"    held by      body 0 held by person part 'hand' from frame {HOLD_FROM} to {HOLD_TO}; grip (object in hand frame) {np.round(scene['grip'][:3, 3], 3).tolist()} m")
        lines.append("    joints       part  parent  type   angle frame 0 / 14 / 25 / 36 (rad; hinge: about its axis, ball: rotation vector)  observed range")
        names = [n for n, *_ in PERSON_PARTS] + ["hand"]
        parents = [q for _, q, *_ in PERSON_PARTS] + [4]
        types = [t for _, _, t, _ in PERSON_PARTS] + ["ball"]
        for j in range(1, len(names)):
            turn = Rotation.from_matrix(np.einsum("fji,fjk->fik", parts[:, parents[j], :3, :3], parts[:, j, :3, :3])).as_rotvec()
            angle = turn[:, 0] if types[j] == "hinge" else np.linalg.norm(turn, axis=1)
            shown = " / ".join(f"{turn[f, 0]:.2f}" if types[j] == "hinge" else str(np.round(turn[f], 2).tolist()) for f in (0, 14, 25, 36))
            off_axis = f"  off-axis {np.abs(turn[:, 1:]).max():.1e}" if types[j] == "hinge" else ""
            lines.append(f"      {names[j]:16} {names[parents[j]]:16} {types[j]:6} {shown}  [{angle.min():.2f}, {angle.max():.2f}]{off_axis}")
        lines.append(f"    person root  pelvis path per frame; facing {scene['facing']:.2f} rad; arm reach gap max {1000 * scene['arm_gap']:.1f} mm; part-object contacts before the search {scene['person_contacts']}")
    return "\n".join(lines)


def clip_videos(folder, scene, tracks, seen, pred, k):
    import cv2
    frames = [cv2.imread(str(folder / "frames" / f"{f:03d}.png")) for f in range(FRAMES)]
    queried = np.flatnonzero(seen[:k + 1].any(0))[::4]
    scale = RENDER_SIZE / SIZE
    for name, marked in (("input", False), (f"tracks_{k}", True)):
        writer = cv2.VideoWriter(str(folder / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (RENDER_SIZE, RENDER_SIZE))
        assert writer.isOpened(), "no mp4 writer"
        for f, image in enumerate(frames):
            image = image.copy()
            if marked:
                for p in queried:
                    for points, colour, size in ((tracks, (40, 170, 40) if seen[f, p] else (170, 220, 170), 5), (pred, (30, 30, 220), 2)):
                        cam = to_cam(points[f, p], scene["eye"][f], scene["rot"][f])
                        if cam[2] > NEAR:
                            cv2.circle(image, tuple(int(x) for x in pixels(cam) * scale), size, colour, -1 if size == 2 else 1)
                cv2.putText(image, f"frame {f} {'video' if f <= k else 'forecast'}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            writer.write(image)
        writer.release()


def run_clip(job):
    name, home, folder, body = job
    home, folder = Path(home), Path(folder) / name
    scene = clip_scene(name, home, gso_catalog(), body)
    saved = np.load(folder / "scene.npz")
    assert np.array_equal(saved["poses"], scene["poses"]), "rebuilt scene differs from the rendered one"
    render = np.load(folder / "render.npz")
    tracks, seen, owner, on_person, parts = clip_tracks(scene)
    result = dict(render=clip_render_check(scene, render, tracks, seen, owner, on_person), moving_bodies=clip_moving_bodies(scene), seen_share=float(seen.mean()), person_fit=scene.get("person_fit"))
    columns = {"objects": ~on_person, "person": on_person}
    shapes = {which: [pieces_for(t["name"], home, which, None) for t in scene["things"]] for which in CLIP_SHAPES}
    surfaces = [mesh_file(fetch(t["name"], home) / "visual_geometry.obj") for t in scene["things"]]
    for k in CLIP_CUTOFFS:
        fitted, blind = fit_poses(scene, k, tracks)
        result[k] = dict(fit_error=float(pose_error(fitted, scene["poses"][:k + 1], scene)), blind=blind, step2=clip_step2_text(scene, fitted, k))
        runs = {}
        for which, pieces in shapes.items():
            world = chain_world(scene, fitted, k, pieces)
            replayed = play_world(world, k, home)[0]
            runs[which] = (world, np.concatenate([fitted, replayed]))
            result[k][f"play_error_mm_{which}"] = float(1000 * pose_error(replayed, scene["poses"][k + 1:], scene))
        guesses = {}
        if scene["person"] is not None:
            for kind in ("person_still", "person_constant_speed"):
                rows, hand = person_guess(scene["person"], scene["hand"], k, kind == "person_still")
                world = dict(runs["true"][0], hand=hand, person=rows, grab=HOLD_FROM if k >= HOLD_FROM else -1, release=-1)
                guesses[kind] = (world, np.concatenate([fitted, play_world(world, k, home)[0]]), person_matrices(rows[:FRAMES], hand[:FRAMES]))
        start = time.time()
        corrected, correction = clip_correct(scene, fitted, k, home, shapes["true"], tracks, seen, scene["seed"])
        result[k]["correction"] = dict(correction or {}, seconds=time.time() - start)
        if corrected is not None:
            runs["fitted_values"] = (runs["true"][0], np.concatenate([fitted, corrected[k + 1:]]))
        readouts = {f"{which}_ray": (which, None, None) for which in runs} | {"true_ray_mesh": ("true", None, surfaces), "true_ray_mesh_depth": ("true", (render["depth"], render["seg"]), surfaces)}
        if "fitted_values" in runs:
            readouts["fitted_values_ray_mesh"] = ("fitted_values", None, surfaces)
        readouts |= {f"{kind}_ray_mesh": (kind, None, surfaces) for kind in guesses}
        for label, (which, depth, faces) in readouts.items():
            world, poses, carriers = guesses[which] if which in guesses else (*runs[which], parts)
            pred, stats = clip_readout(scene, world, poses, carriers, tracks, seen, owner, on_person, k, home, depth, faces)
            result[k][label] = dict(stats, **{part: clip_scores(scene, pred, tracks, seen, k, cols) for part, cols in columns.items() if cols.any()})
            if label == "true_ray_mesh":
                np.save(folder / f"pred_{k}.npy", pred)
                clip_videos(folder, scene, tracks, seen, pred, k)
    np.save(folder / "tracks.npy", tracks)
    np.save(folder / "seen.npy", seen)
    return name, result


def print_clips(results):
    for name, r in results.items():
        print(f"clip {name}: render check {r['render']}; moving bodies {r['moving_bodies']}; seen share {r['seen_share']:.2f}; person fit {r['person_fit']}")
        for k in CLIP_CUTOFFS:
            x = r[k]
            print(f"  cutoff {k}: fit error {x['fit_error']:.1e} m, blind {x['blind']}, play error mm true {x['play_error_mm_true']:.2e} grid {x[f'play_error_mm_{PATHS[64]}']:.2e}, correction {x['correction']}")
            print(x["step2"])
            for label in [l for l in x if isinstance(x[l], dict) and "queried" in x[l]]:
                for part in ("objects", "person"):
                    if part in x[label]:
                        s = x[label][part]
                        print(f"    {label:28} {part:8} " + "  ".join(f"{n} {s[n]:.3f} ({s[n + '_n']})" for n in ("seen", "hidden", "future", "moving_seen", "moving_hidden", "moving_future")) + f"   queried {x[label]['queried']} wrong body {x[label]['wrong_body']} missed {x[label]['missed']} from depth {x[label]['from_depth']}")


def print_chain(results, cutoffs):
    print(f"{len(results)} scenes; fit pose error max {max(r[k]['fit_error'] for r in results.values() for k in cutoffs):.2e} m; frame-bodies fitted blind (under 3 points seen, hidden points used): {sum(r[k]['blind'] for r in results.values() for k in cutoffs)}, of them moving: {sum(r[k]['blind_moving'] for r in results.values() for k in cutoffs)}")
    for k in cutoffs:
        print(f"cutoff frame {k}")
        print(f"  {'shape':32}" + "".join(f"{n:>16}" for n in (*CHAIN_MASKS, "future_all")) + "  exact  exact, none blind at cutoff  lifted  play error mm median/max  seconds")
        for which in CHAIN_SHAPES:
            row = f"  {which:32}"
            for n in (*CHAIN_MASKS, "future"):
                v = torch.tensor([r[k][which][n] for r in results.values()])
                row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
            exact = sum(all(r[k][which][n] == 1.0 or np.isnan(r[k][which][n]) for n in (*CHAIN_MASKS, "future")) for r in results.values())
            err = np.array([r[k][which]["play_error_mm"] for r in results.values()])
            clean = [r for r in results.values() if not r[k]["blind_now"]]
            exact_clean = sum(all(r[k][which][n] == 1.0 or np.isnan(r[k][which][n]) for n in (*CHAIN_MASKS, "future")) for r in clean)
            print(row + f"  {exact}/{len(results)}  {exact_clean}/{len(clean)}  {sum(r[k][which]['lifted'] for r in results.values()):.0f}  {np.median(err):.3g}/{err.max():.3g}  {np.mean([r[k][which]['seconds'] for r in results.values()]):.1f}")


def sphere_directions(count):
    i = np.arange(count) + 0.5
    z, angle = 1 - 2 * i / count, np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sqrt(1 - z ** 2) * np.cos(angle), np.sqrt(1 - z ** 2) * np.sin(angle), z], 1)


def box_core(shape):
    radius = 0.0 if shape == "sharp" else float(shape.split("_")[1][:-2]) / 1000
    half = BOX_HALF - radius
    return np.array([[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])]), radius


def box_build(shape, cores, radius):
    spec = mj_spec(BOX_MATERIAL)
    mass = BOX_DENSITY * np.prod(2 * BOX_HALF)
    sides = (2 * BOX_HALF) ** 2
    for i, core in enumerate(cores):
        body = spec.worldbody.add_body(name=f"thing{i}", pos=[50 + 3 * i, 0, 2])
        body.add_freejoint()
        body.mass, body.explicitinertial, body.ipos = mass, 1, [0, 0, 0]
        body.fullinertia = [*(mass / 12 * (sides.sum() - sides)), 0, 0, 0]
        hull = core if shape == "sharp" or shape.startswith("margin") else (core[:, None] + radius * sphere_directions(SPHERE_DIRECTIONS)[None]).reshape(-1, 3)
        spec.add_mesh(name=f"thing{i}_0", uservert=hull.flatten())
        body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=f"thing{i}_0", friction=[BOX_MATERIAL[0], 0.005, 0.0001], solref=solref(BOX_MATERIAL[1]),
                      margin=radius if shape.startswith("margin") else 0.0)
    return spec.compile()


def box_surface(count, rng):
    points = rng.uniform(-BOX_HALF, BOX_HALF, (count, 3))
    face = rng.integers(3, size=count)
    points[np.arange(count), face] = BOX_HALF[face] * rng.choice([-1, 1], count)
    return points


def box_play(m, d, k, frames=FRAMES):
    poses = np.zeros((frames - k, m.nbody - 1, 4, 4))
    for f in range(frames - k):
        poses[f] = np.stack([mj_read(m, d, i)[0] for i in range(m.nbody - 1)])
        mj_step_frame(m, d)
    return poses


def box_scene(job):
    seed, shape, scenario = job
    rng = np.random.default_rng(seed)
    core, radius = box_core(shape)
    count = 2 if scenario == "pair" else 1
    m = box_build(shape, [core] * count, radius)
    d = mj.MjData(m)
    for i in range(count):
        mj_set_state(m, d, i, matrix([50 + 3 * i, 0, 2], [0, 0, 0, 1]), np.zeros(3), np.zeros(3))
    if scenario == "pair":
        mj_set_state(m, d, 0, matrix([0, 0, BOX_HALF[2] + 1e-3], Rotation.from_euler("z", rng.uniform(0, 2 * np.pi)).as_quat()), np.zeros(3), np.zeros(3))
        for _ in range(SETTLE):
            mj_step_frame(m, d)
        mj_set_state(m, d, 0, mj_read(m, d, 0)[0], np.zeros(3), np.zeros(3))
        orn = Rotation.random(random_state=rng.integers(1 << 31))
        speed, spin = np.array([*rng.uniform(-0.3, 0.3, 2), 0.0]), rng.uniform(0, 5)
        mj_set_state(m, d, 1, matrix([*rng.uniform(-0.04, 0.04, 2), 2 * BOX_HALF[2] + np.linalg.norm(BOX_HALF) + rng.uniform(0.02, 0.25)], orn.as_quat()), speed, Rotation.random(random_state=rng.integers(1 << 31)).apply([spin, 0, 0]))
    else:
        orn = Rotation.random(random_state=rng.integers(1 << 31))
        axis = rng.normal(size=3)
        mj_set_state(m, d, 0, matrix([0, 0, np.linalg.norm(BOX_HALF) + rng.uniform(0.25, 0.75)], orn.as_quat()), np.array([*rng.uniform(-1, 1, 2), rng.uniform(0, 1)]), axis / np.linalg.norm(axis) * rng.uniform(0, 15))
    mj.mj_forward(m, d)
    assert mj_deepest_overlap(m, d)[0] < MJ_START_OVERLAP, "boxes start overlapping"
    eye, _, rot = camera(rng)
    scene = dict(things=[dict(points=box_surface(POINTS, rng)) for _ in range(count)], eye=eye, rot=rot)
    starts = {}
    poses = np.zeros((FRAMES, count, 4, 4))
    for f in range(FRAMES):
        if f in CUTOFFS_FUTURE:
            mj.mj_forward(m, d)
            starts[f] = (d.qpos.copy(), d.qvel.copy(), mj_deepest_overlap(m, d)[0])
        poses[f] = np.stack([mj_read(m, d, i)[0] for i in range(count)])
        mj_step_frame(m, d)
    truth_all = points_world(scene, poses)
    result = {}
    for k in CUTOFFS_FUTURE:
        truth = truth_all[k:]
        result[k] = {}
        for rung, (nudge, sigma) in BOX_RUNGS.items():
            rng_k = np.random.default_rng([seed, k])
            replay = box_build(shape, [moved_parts([core], sigma, rng_k)[0] for _ in range(count)], radius) if sigma else m
            e = mj.MjData(replay)
            e.qpos[:], e.qvel[:] = starts[k][0], starts[k][1]
            for i in range(count):
                e.qpos[7 * i:7 * i + 3] += rng_k.normal(0, nudge, 3) if nudge else 0.0
            lifted = mj_lift_overlaps(replay, e, starts[k][2])
            pred = points_world(scene, box_play(replay, e, k))
            result[k][rung] = scores(pred, truth, scene, k)
            result[k][rung]["mm"] = float(np.linalg.norm(pred - truth, axis=-1).mean() * 1000)
            result[k][rung]["lifted"] = float(lifted)
    return (shape, scenario, seed), result


def run_rounding(args):
    jobs = [(s, shape, scenario) for scenario in ("floor", "pair") for shape in BOX_SHAPES for s in range(args.scenes)]
    with Pool(args.workers) as pool:
        results = dict(pool.map(box_scene, jobs, chunksize=4))
    Path(args.out).write_text(json.dumps({"/".join(map(str, key)): r for key, r in results.items()}))
    for scenario in ("floor", "pair"):
        for k in CUTOFFS_FUTURE:
            print(f"{scenario}, cutoff frame {k} ({k / FPS:.2f} s), future APD of moving points, mean point distance mm, scenes exact")
            for shape in BOX_SHAPES:
                rows = [r[k] for (sh, sc, _), r in results.items() if sh == shape and sc == scenario]
                cells = []
                for rung in BOX_RUNGS:
                    v = torch.tensor([r[rung]["all"] for r in rows])
                    cells.append(f"{rung} {v.nanmean().item():.3f}+-{spread(v):.3f} {np.mean([r[rung]['mm'] for r in rows]):6.1f} mm {sum(r[rung]['all'] == 1.0 for r in rows)}/{int((~v.isnan()).sum())}")
                print(f"  {shape:11}  " + "   ".join(cells))


def run_scene_mj(seed, models, home, cutoffs, rungs, held, truth_pieces, margin):
    start = time.time()
    scene = make_scene_mj(seed, models, home, cutoffs, held, truth_pieces, margin)
    seconds = {"scene": time.time() - start}
    truth_all = points_world(scene, scene["poses"])
    result = {"heights_min": float(scene["heights"].min()), "heights_max": float(scene["heights"].max()), "overlap": scene["overlap"]}
    for k in cutoffs:
        truth = truth_all[k:]
        rng = np.random.default_rng([seed, k])
        result[k] = {}
        for rung in rungs:
            start = time.time()
            redrawn = 0
            while True:
                try:
                    poses, lifted = replay_mj(scene, k, rung, home, rng, truth=truth_pieces, margin=margin)
                    break
                except OverlapNotLifted:
                    assert rung.startswith(NOISE_PREFIX)
                    redrawn += 1
                    assert redrawn <= 50, f"scene {seed} cutoff {k} {rung}: {redrawn} draws not lifted"
            pred = np.concatenate([truth[:1], points_world(scene, poses)])
            seconds[f"{rung}/{k}"] = time.time() - start
            result[k][rung] = scores(pred, truth, scene, k)
            result[k][rung]["lifted"] = float(lifted)
            result[k][rung]["redrawn"] = redrawn
    result["seconds"] = seconds
    return seed, result


def run_scene_versions(seed, models, home, cutoffs, rungs, truth_pieces, margin):
    scene = make_scene_mj(seed, models, home, cutoffs, False, truth_pieces, margin)
    truth_all = points_world(scene, scene["poses"])
    result = {"redrawn": {}}
    for k in cutoffs:
        truth = truth_all[k:]
        rng = np.random.default_rng([seed, k])
        result[k] = {}
        for rung in rungs:
            versions, redrawn = [], 0
            while len(versions) < VERSIONS:
                try:
                    poses, _ = replay_mj(scene, k, rung, home, rng, truth=truth_pieces, margin=margin)
                except OverlapNotLifted:
                    redrawn += 1
                    assert redrawn <= VERSIONS, f"scene {seed} cutoff {k} {rung}: {redrawn} draws not lifted"
                    continue
                versions.append(np.concatenate([truth[:1], points_world(scene, poses)]))
            versions = np.stack(versions)
            result["redrawn"][f"{rung}/{k}"] = redrawn
            each = [scores(v, truth, scene, k) for v in versions]
            result[k][f"{rung}/one_version"] = {h: float(np.mean([e[h] for e in each])) for h in each[0]}
            result[k][f"{rung}/average"] = scores(versions.mean(0), truth, scene, k)
            result[k][f"{rung}/median"] = scores(np.median(versions, 0), truth, scene, k)
            result[k][f"{rung}/best_of_versions"] = max(each, key=lambda e: e["all"])
    return seed, result


def correction_world(scene, home):
    m = mj_build(scene["things"], scene["floor"], [pieces_for(t["name"], home, "true", None) for t in scene["things"]], home)
    base = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), friction=m.geom_friction.copy(), solref=m.geom_solref.copy())
    return m, mj.MjData(m), base


def correction_play(world, scene, bodies, values, frames):
    m, d, base = world
    m.body_mass[:], m.body_inertia[:], m.geom_friction[:], m.geom_solref[:] = base["mass"], base["inertia"], base["friction"], base["solref"]
    for i, v in zip(bodies, values.reshape(-1, 9)):
        body = mj_address(m, i)[0]
        m.body_mass[body] = base["mass"][body] * v[0]
        m.body_inertia[body] = base["inertia"][body] * v[0]
        m.geom_friction[m.geom_bodyid == body, 0] = v[1]
        m.geom_solref[m.geom_bodyid == body] = solref(v[2])
    mj.mj_setConst(m, d)
    mj.mj_copyState(m, scene["snapshots"][0], d, mj.mjtState.mjSTATE_INTEGRATION)
    for i, v in zip(bodies, values.reshape(-1, 9)):
        body, _, dof = mj_address(m, i)
        pose = mj_read(m, d, i)[0]
        com = pose[:3, 3] + pose[:3, :3] @ m.body_ipos[body]
        d.qvel[dof:dof + 3] += v[3:6] + np.cross(v[6:9], pose[:3, 3] - com)
        d.qvel[dof + 3:dof + 6] += pose[:3, :3].T @ v[6:9]
    poses = np.zeros((frames, len(scene["things"]), 4, 4))
    for f in range(frames):
        poses[f] = np.stack([mj_read(m, d, i)[0] for i in range(len(scene["things"]))])
        mj_step_frame(m, d)
    return poses


def correction_random(evaluate, n, budget, rng):
    evaluate(np.zeros(n))
    for _ in range(budget - 1):
        evaluate(rng.uniform(-1, 1, n))


def correction_rounds(evaluate, n, seed):
    rounds = Rounds(n, Search(plays=CORRECTION_BUDGET, widest=CORRECTION_BOX, seed=seed))
    while rounds.going():
        rounds.keep([evaluate(z) for z in rounds.draw()])


def correction_least_squares(residual, n, budget):
    z, r = np.zeros(n), residual(np.zeros(n))
    used, damping, jacobian = 1, 1e-2, None
    while used < budget:
        if jacobian is None:
            if used + n + 1 > budget:
                return
            jacobian = np.stack([(residual(z + LM_STEP * e) - r) / LM_STEP for e in np.eye(n)], 1)
            used += n
        normal = jacobian.T @ jacobian
        step = np.linalg.solve(normal + damping * np.diag(np.maximum(np.diag(normal), LM_FLOOR * np.diag(normal).max())) + 1e-12 * np.eye(n), -jacobian.T @ r)
        trial = residual(z + step)
        used += 1
        if trial @ trial < r @ r:
            z, r, damping, jacobian = z + step, trial, max(damping / 3, 1e-7), None
        else:
            damping *= 4


def correction_errors(values, truth):
    v, t = values.reshape(-1, 9), truth.reshape(-1, 9)
    return dict(mass=float(np.mean(np.abs(v[:, 0] / t[:, 0] - 1))), friction=float(np.mean(np.abs(v[:, 1] - t[:, 1]))), bounce=float(np.mean(np.abs(v[:, 2] - t[:, 2]))),
                speed=float(np.mean(np.linalg.norm(v[:, 3:6] - t[:, 3:6], axis=1))), spin=float(np.mean(np.linalg.norm(v[:, 6:9] - t[:, 6:9], axis=1))))


def run_scene_correction(seed, models, home, cutoffs, error):
    assert len(cutoffs) == 1, "correction plays from frame 0 to one cutoff"
    k = cutoffs[0]
    scene = make_scene_mj(seed, models, home, [0, k])
    truth_all = points_world(scene, scene["poses"])
    bodies = [i for i, t in enumerate(scene["things"]) if t["kind"] == "thrown"]
    truth = np.concatenate([[1.0, scene["things"][i]["friction"], scene["things"][i]["bounce"], *np.zeros(6)] for i in bodies])
    rng = np.random.default_rng([seed, 7])
    guess = np.concatenate([[rng.uniform(0.7, 1.3), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), *rng.uniform(-0.1, 0.1, 3), *rng.uniform(-1, 1, 3)] for _ in bodies])
    guess = truth + error * (guess - np.tile([1.0, 0, 0, *np.zeros(6)], len(bodies)))
    guess = np.clip(guess, np.tile(CORRECTION_LOW, len(bodies)), np.tile(CORRECTION_HIGH, len(bodies)))
    scale = np.tile(CORRECTION_RANGE, len(bodies))
    scale[0::9] = CORRECTION_RANGE[0] * guess[0::9]
    values_of = lambda z: np.clip(guess + np.clip(z, -CORRECTION_BOX, CORRECTION_BOX) * scale, np.tile(CORRECTION_LOW, len(bodies)), np.tile(CORRECTION_HIGH, len(bodies)))
    video = truth_all[:k + 1]
    mask = scene["seen"][:k + 1] & moving_points(video, scene).numpy()[None]
    assert mask.any(), f"scene {seed}: no moving point seen before the cutoff"
    world = correction_world(scene, home)
    result = {"bodies": len(bodies), "values": len(truth)}
    for method in CORRECTION_METHODS:
        start = time.time()
        tried = []

        def residual(z):
            gap = points_world(scene, correction_play(world, scene, bodies, values_of(z), k + 1)) - video
            tried.append((float(np.linalg.norm(gap, axis=-1)[mask].mean()), z.copy()))
            return gap[mask].ravel()

        def evaluate(z):
            residual(z)
            return tried[-1][0]

        method_rng = np.random.default_rng([seed, 11])
        if method == "true_values":
            best = truth
        else:
            if method == "none":
                evaluate(np.zeros(len(truth)))
            if method == "random_best_of_k":
                correction_random(evaluate, len(truth), CORRECTION_BUDGET, method_rng)
            if method == "search_in_rounds":
                correction_rounds(evaluate, len(truth), [seed, 11])
            if method == "least_squares":
                correction_least_squares(residual, len(truth), CORRECTION_BUDGET)
            best = values_of(min(tried, key=lambda t: t[0])[1])
        poses = correction_play(world, scene, bodies, best, FRAMES)
        fit_gap = np.linalg.norm(points_world(scene, poses[:k + 1]) - video, axis=-1)[mask].mean()
        result[method] = dict(fit_mm=float(fit_gap * 1000), apd=scores(points_world(scene, poses[k:]), truth_all[k:], scene, k), errors=correction_errors(best, truth),
                              plays=len(tried), seconds=time.time() - start)
    return seed, result


def print_correction(results):
    n = sum(not np.isnan(r["none"]["apd"]["all"]) for r in results.values())
    print(f"correction, {len(results)} scenes ({n} with moving points after the cutoff), fitted values per scene: mean {np.mean([r['values'] for r in results.values()]):.1f} ({np.mean([r['bodies'] for r in results.values()]):.1f} thrown bodies x 9)")
    print(f"  {'method':18}{'fit mm':>16}{'future APD all':>18}" + "".join(f"{h:>16}" for h in HORIZONS) + "".join(f"{v + ' err':>13}" for v in CORRECTION_VALUES) + "   plays  seconds  exact")
    for method in CORRECTION_METHODS:
        fit = torch.tensor([r[method]["fit_mm"] for r in results.values()])
        row = f"  {method:18}  {fit.mean().item():7.3f}+-{spread(fit):6.3f}"
        for h in ["all", *HORIZONS]:
            v = torch.tensor([r[method]["apd"].get(h, float("nan")) for r in results.values()])
            row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
        row += "".join(f"  {np.mean([r[method]['errors'][v] for r in results.values()]):11.4f}" for v in CORRECTION_VALUES)
        exact = sum(r[method]["apd"]["all"] == 1.0 for r in results.values())
        print(row + f"   {np.mean([r[method]['plays'] for r in results.values()]):5.0f}  {np.mean([r[method]['seconds'] for r in results.values()]):7.1f}  {exact}/{n}")
    print("  paired future APD all against random_best_of_k (mean +- spread of the per-scene difference, scenes better / worse):")
    for method in CORRECTION_METHODS:
        diff = np.array([r[method]["apd"]["all"] - r["random_best_of_k"]["apd"]["all"] for r in results.values()])
        diff = diff[~np.isnan(diff)]
        print(f"    {method:18} {diff.mean():+.3f}+-{spread(diff):.3f}  {int((diff > 0).sum())}/{int((diff < 0).sum())}")


def run_scene(job):
    seed, models, home, cutoffs, test, rungs, truth, margin, error = job
    if test == "correction":
        return run_scene_correction(seed, models, Path(home), cutoffs, error)
    if test in ("mujoco", "held"):
        return run_scene_mj(seed, models, Path(home), cutoffs, rungs, test == "held", truth, margin)
    if test == "versions":
        return run_scene_versions(seed, models, Path(home), cutoffs, rungs, truth, margin)
    if test == "chain":
        return run_scene_chain(seed, models, Path(home), cutoffs)
    if test == "fit_readout":
        return run_scene_fit(seed, models, Path(home), cutoffs)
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


def print_fit_readout(results, cutoffs):
    first = next(iter(results.values()))
    print(f"fit pose error over all frames, max point error in metres: max {max(r['pose_error'] for r in results.values()):.2e}; frame-bodies fitted blind (fewer than 3 points seen): {sum(r['blind'] for r in results.values())} of {sum(r['bodies'] * (max(cutoffs) + 1) for r in results.values())}")
    for k in cutoffs:
        print(f"cutoff frame {k}")
        print(f"  {'rung':22}" + "".join(f"{h:>16}" for h in ["all", *HORIZONS]) + "  exact   speed err m/s (flying, touching)   spin err rad/s (flying, touching)   seconds")
        for rung in FIT_RUNGS:
            row = f"  {rung:22}"
            for h in ["all", *HORIZONS]:
                v = torch.tensor([r[k][rung].get(h, float("nan")) for r in results.values()])
                row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
            exact = sum(r[k][rung]["all"] == 1.0 for r in results.values())
            n = sum(not np.isnan(r[k][rung]["all"]) for r in results.values())
            rows = [x for r in results.values() for x in r[k][rung]["velocity"] if x["moving"]]
            cells = []
            for key in ("speed", "spin"):
                cells.append(" / ".join(f"{np.median([x[key] for x in rows if x['free'] == free] or [np.nan]):.3f}" for free in (True, False)))
            lately = [r[k]["contact_lately"] for r in results.values() if r[k][rung]["all"] != 1.0 and not np.isnan(r[k][rung]["all"])]
            print(row + f"  {exact}/{n}   {cells[0]}   {cells[1]}   {np.mean([r[k][rung]['seconds'] for r in results.values()]):.1f}   not exact: {len(lately)}, with a contact in the last {CONTACT_LOOKBACK} frames: {sum(lately)}")


def print_readout(results):
    print("readout, APD of the true world's query rays carried by the true poses (mean over scenes)")
    print(f"  {'rays':16}" + "".join(f"{n:>16}" for n in ("static_seen", "moving_seen", "moving_hidden", "moving_future")) + "  wrong body  no hit  rays   gap mm median/90th")
    for kind in QUERY_KINDS:
        row = f"  {kind:16}"
        for name in ("static_seen", "moving_seen", "moving_hidden", "moving_future"):
            v = torch.tensor([r["readout"][kind][name] for r in results.values()])
            row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
        wrong, miss, total = (sum(r["readout"][kind]["wrong_body"][j] for r in results.values()) for j in range(3))
        gap = np.concatenate([r["readout"][kind]["gap_mm"] for r in results.values()])
        print(row + f"  {wrong / total:.4f}  {miss / total:.4f}  {total}   {np.median(gap):.2f}/{np.percentile(gap, 90):.2f}")


def pick_models(seed, catalog):
    rng = np.random.default_rng([seed, 1])
    still, thrown = rng.integers(3, 7), rng.integers(1, 4)
    names = rng.choice(len(catalog), still + thrown, replace=False)
    return [("still" if i < still else "thrown", catalog[n]) for i, n in enumerate(names)]


def gso_catalog():
    assets = json.load(urllib.request.urlopen(GSO))["assets"]
    catalog = []
    for name, a in sorted(assets.items()):
        bounds = np.array(a["kwargs"]["bounds"])
        longest = float((bounds[1] - bounds[0]).max())
        if LONGEST[0] <= longest <= LONGEST[1]:
            catalog.append((name, longest, float(a["metadata"]["volume"])))
    return catalog


def held_models(seed, catalog):
    return [("still", m) for _, m in pick_models(seed, catalog)][:HELD_MODELS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=int, default=100)
    p.add_argument("--cutoffs", type=int, nargs="+")
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--test", choices=["parts", "ensemble", "mujoco", "held", "shape_grid", "shape_engine", "fit_readout", "chain", "rounding", "versions", "correction", "clips"], default="ensemble")
    p.add_argument("--rungs", nargs="+")
    p.add_argument("--objects", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--truth", default="true")
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--error", type=float, default=1.0)
    p.add_argument("--body", choices=["mannequin", "smplx"], default="mannequin")
    args = p.parse_args()
    if args.test == "rounding":
        return run_rounding(args)
    if args.test == "clips":
        with Pool(min(args.workers, len(CLIPS)), maxtasksperchild=1) as pool:
            results = dict(pool.map(run_clip, [(name, args.home, args.out, args.body) for name in CLIPS]))
        Path(args.out, "clips.json").write_text(json.dumps(results, default=str))
        return print_clips(results)
    args.cutoffs = args.cutoffs or list(HELD_CUTOFFS if args.test in ("held", "chain") else (CORRECTION_CUTOFF,) if args.test == "correction" else (6, 15))
    args.rungs = args.rungs or list({"held": HELD_RUNGS, "versions": VERSION_RUNGS}.get(args.test, MJ_RUNGS))
    catalog = gso_catalog()
    pick = held_models if args.test in ("held", "chain") else pick_models
    jobs = [(s, pick(s, catalog), args.home, args.cutoffs, args.test, args.rungs, args.truth, args.margin, args.error) for s in range(args.scenes)]
    names = sorted({name for _, models, *_ in jobs for _, (name, _, _) in models})
    for name in names:
        fetch(name, Path(args.home))
    if args.test in ("shape_grid", "shape_engine"):
        names = args.objects or sorted({*names, *CUP_NAMES})
        return (run_shape_grid if args.test == "shape_grid" else run_shape_engine)(args, names, Path(args.home))
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = dict(pool.map(run_scene, jobs))
    Path(args.out).write_text(json.dumps(results))
    if args.test == "correction":
        return print_correction(results)
    if args.test == "chain":
        return print_chain(results, args.cutoffs)
    if args.test == "fit_readout":
        print_fit_readout(results, args.cutoffs)
        return print_readout(results)
    for k in args.cutoffs:
        rungs = [r for r in results[next(iter(results))][k] if not r.startswith("seen_")]
        n = sum(not np.isnan(results[s][k][rungs[0]]["all"]) for s in results)
        print(f"cutoff frame {k} ({k / FPS:.2f} s), {n} scenes with moving points")
        if "seen_still" in results[next(iter(results))][k]:
            seen = {kind: np.mean([results[s][k][f"seen_{kind}"] for s in results]) for kind in ("still", "thrown")}
            print(f"  surface seen by then: still {seen['still']:.2f}, thrown {seen['thrown']:.2f}")
        print(f"  {'rung':28}" + "".join(f"{h:>16}" for h in ["all", *HORIZONS]) + "   all within tightest threshold   lifted")
        for rung in rungs:
            row = f"  {rung:28}"
            for h in ["all", *HORIZONS]:
                v = torch.tensor([results[s][k][rung].get(h, float("nan")) for s in results])
                row += f"  {v.nanmean().item():.3f}+-{spread(v):.3f}"
            exact = sum(results[s][k][rung]["all"] == 1.0 for s in results)
            lifted = sum(results[s][k][rung].get("lifted", 0.0) for s in results)
            print(row + f"   {exact}/{n}   {lifted:.0f}")
    if args.test in ("mujoco", "held"):
        for name in results[next(iter(results))]["seconds"]:
            print(f"  seconds {name:34} {np.mean([results[s]['seconds'][name] for s in results]):.2f}")
        overlaps_mm = np.array([v for s in results for v in results[s]["overlap"].values()]) * 1000
        print(f"  deepest contact overlap in the true runs at the cutoffs, mm: median {np.median(overlaps_mm):.2f}, 90th percentile {np.percentile(overlaps_mm, 90):.2f}, max {overlaps_mm.max():.2f}")
        print(f"  centre height over all scenes: min {min(results[s]['heights_min'] for s in results):.3f}, max {max(results[s]['heights_max'] for s in results):.3f}")

if __name__ == "__main__":
    main()
