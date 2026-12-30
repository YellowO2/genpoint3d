# Training stages 1 and 3: scenes of basic shapes, still or some of them moving, under a walking camera, the true shapes known
import argparse
import copy
import functools
import itertools
import multiprocessing
import os
import pickle
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np
import torch
import trimesh
from mujoco.rendering.classic import gl_context
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from genpoint3d.inputs.mujoco_clips import FRICTION, ROLLING, SPINNING, looking, min_jerk, new_world, real_shake, slide_speed, still_body
from genpoint3d.inputs.mujoco_clips import draw as drawn_from
from genpoint3d.inputs.pi4_tokens import Pi4Reader, saved_tokens, written
from genpoint3d.inputs.scanned_things import SHINE as SCAN_SHINE, picture, placed_as, skins, solid, some_things, true_outlines
from genpoint3d.inputs.Simulator import Simulator
from genpoint3d.inputs.Unstable import Unstable
from genpoint3d.model.shape_slots import FPS, FRAMES, HAIRLINE, LABELS, PATCHES, Shapes, bent, half_width

KINDS = ("box", "rod", "ball", "cone")
EASY, EXACTLY, VARIED = "EASY" in os.environ, int(os.environ.get("EXACTLY", 0)), "VARIED" in os.environ
COMPOUND, FAR, SCANS = "COMPOUND" in os.environ, "FAR" in os.environ, "SCANS" in os.environ
WALK, MOVES = int(os.environ.get("WALK", 0)), "MOVES" in os.environ
CACHE = Path.home() / "scratch/cache"
OUT, LOOKS = CACHE / os.environ.get("BLOCKS", "blocks_easy" if EASY else "blocks384"), CACHE / "blocks384/looks.npz"
TRAIN, HELD_OUT = range(1000), range(900_000, 900_100 if SCANS else 900_050)
MOVING, MOVING_HELD_OUT = range(100_000, 900_000), range(950_000, 950_100)
STILL, NOTES = ("b0", "b900"), ("pi4motion", "pi4point", "pi4camera")
DATA = Path.home() / "data"
SKIES, MATERIALS = DATA / "open_skies" if FAR else DATA / "skies", DATA / "materials"
CROP, CROPS_EACH, FLATTEST, SKY, NOISES = 256, 1, 14.0, 1024, 32
FLOOR_PIXELS, FLOOR_PATCHES = 4096, (3, 1.2, 0.5)
WILD, SHARED, ALIKE, FEW_LOOKS = 0.1, 0.5, 0.3, (1, 4)
BLOCKS, BLOCK_SHARES, WALLS = ("wood", "stone", "cloth", "painted", "plain"), (0.3, 0.17, 0.13, 0.2, 0.2), ("stone", "painted", "plain", "wood")
MOST_SHAPES, GROUPS, IN_GROUP = 250, (12, 36), (1, 8)
SCALES, SCALE_SHARES = ((0.6, 2.0), (0.2, 0.6), (0.08, 0.2)), (0.25, 0.5, 0.25)
THINNEST, CORE = 0.012, 0.004
CORNERS, ROUNDEST, TOUCH, DROPS, RESTING = (6, 12), 0.5, 32, 12, 0.02
FOV, CLEAR, PATHS, VIEWS, FILMINGS = (31.0, 97.0), 0.25, 400, 20, 4
CELLS, CELLS_COVERED, NEAREST = 10, 0.45, 0.05
LEAST_IN_VIEW, CLEAR_PIXELS, LEAST_COVERED, MOST_OF_VIEW = 15, 60, 0.35, 0.4
DENSITY, BOUNCE, HULL, FLAT = (200, 1500), (0.0, 0.5), 48, 2e-4
SETTLING, THICK_AIR, COARSER = 60, (3000, 5), 2
THROWN, FROM, TOWARDS, HIGH = (1, 4), 2.0, 1.0, (0.0, 0.5)
SIZES, SINK, MOVED, LEAST_MOVING, JOINED = (1.0, 4.5), 0.1, 0.1, 0.02, 0.002
CHECKED = (0, FRAMES // 2, FRAMES - 1)
BRIGHTNESS, SMOOTHING, FINER, SUNS = (80, 135), 4, 2, 4
REACH, HEIGHT, BULBS, SHINE, WALLED, DRAWN = (0.7, 3.5), (0.4, 2.2), 4, 0.8, 0.6, FRAMES
FORMS, FORM_SHARES = ("box", "rod", "cone", "ball", "disc", "arch", "tube"), (0.25, 0.17, 0.15, 0.13, 0.12, 0.09, 0.09)
EASY_SHAPES, ON_ANOTHER, HOLDS, SPREAD, APART = (3, 10), 0, 0.22, 1.2, 0.05
if EASY:
    WILD, SHARED, ALIKE, BLOCK_SHARES = 0, 0, 0, BLOCK_SHARES if COMPOUND else (0.12, 0.08, 0, 0.2, 0.6)
    LEAST_IN_VIEW, CLEAR_PIXELS, LEAST_COVERED, CELLS_COVERED = 3, 600, 0.06, 0.06
    REACH, HEIGHT, BULBS, SHINE, WALLED, DRAWN = (3.0, 9.0), (1.2, 3.5), 1, 0.3, 0, 1
    FORM_SHARES = (0.25, 0.2, 0.2, 0.2, 0.15, 0, 0)
IN_PICTURE, LIFTS, LYING, SCALED = (0.02, 0.3) if EXACTLY else (0.1, 0.7), (8, 65), 1 / 3, (0.5, 1.6)
SKIN, FREE_OF, THINGS_SHARES, STUCK, FLUSH, SUNK, CUT, CUT_BY, SHOWN = 3000, 0.03, (0.6, 0.4), 0.7, (0.02, 0.04), (0.05, 0.15), 0.2, (0.1, 0.5), 0.4
MOST_IN_PILE, BROKEN_SKIES = 10, ("courtyard", "interior", "night")
STUCK_ALIKE, LOOSE_ALIKE, BANDED, TOLD_APART = 0.6, 0.4, 0.2, 60
NEAT, HOLD, AGAIN, SUITS, SMALLEST, STEADY = 0.8, (0.01, 0.02), 0.6, ((0.2, 0.4), (0.45, 0.9), (1.5, 2.8)), 0.07, 0.08
FLAT_FORMS = ("box", "disc")
if VARIED:
    TOUCH, PATHS, CHECKED, LEAST_COVERED, CELLS_COVERED = 256, 100, (0,), 0.015, 0
if COMPOUND:
    CLEAR_PIXELS, MOST_OF_VIEW, APART, BRIGHTNESS = 250, 0.15, 0.2, (105, 145)
AROUND, OF_THE_WALKS_AROUND, WALKED, PASSED_BY, NEARER, STRIDE, LONGEST = (60, 180), 0.8, (0.4, 1.2), (0.3, 0.8), (0.7, 1.3), (0.4, 1.2), 12
WALKS, GOOD_WALKS, MOST_NEAR, IN_COMMON, GLANCES = 200, 10, 0.35, 0.5, 15
if WALK:
    DRAWN = WALK
THING, TOSSED, TOSSED_FROM, TOSSED_ABOUT, ARRIVES, STILL_CLEAR = (1.3, 2.6), 0.6, ((-5, -5, 1), (5, 5, 5)), 4, 1, 0.5
if MOVES:
    DRAWN, CHECKED = FRAMES, (0, FRAMES // 2, FRAMES - 1)
STREET, ROAD, FACADES, BUILDING, BETWEEN = (40, 120), (150, 250), (6, 20), ((3, 28), (6, 14), (4.5, 25)), 8
LOW_WALL, WALL_SHARE, POLES, POLES_APART, POLE_BEFORE = ((8, 40), (0.2, 0.4), (1, 3)), 0.15, ((0.1, 0.3), (3.2, 9)), (12, 40), (0.6, 2.5)
FAR_LOOKS, FAR_SHARES, BIG = ("facade", "windows", "stone", "painted", "plain"), (0.2, 0.4, 0.15, 0.15, 0.1), 3.1
FAR_TILES, FACADE_TILES, WINDOW_TILES, PANE = (3, 6), (16, 28), (5, 8), ((0.35, 0.7), (0.4, 0.65))
SIGHT, SUN_AWAY, FEWEST_BIG, BIG_COVERED = 40, 150, 2, 0.05
if FAR:
    LIFTS = (3, 25)
if SCANS:
    IN_PICTURE, CUT, SHOWN, CLEAR_PIXELS, MOST_OF_VIEW = (0.15, 0.5), 0, 0.85, 2500, 0.5
    AROUND, NEARER, LEAST_TURNED, ENDS_AT, CLEAR_IN, MOST_NEAR, IN_COMMON = (75, 240), (0.55, 1.8), 60, (8, 50), 3, 0.6, 0.25


def log_uniform(rng, low, high, size=None):
    return np.exp(rng.uniform(np.log(low), np.log(high), size))


def one_shape(rng, scale):
    kind = rng.integers(len(KINDS))
    look = rng.random()
    if look < 0.6:
        size = scale * log_uniform(rng, 0.15, 1, 3)
    elif look < 0.8:
        size = scale * np.array([*log_uniform(rng, 0.02, 0.1, 2), 1])
    else:
        size = scale * np.array([*log_uniform(rng, 0.4, 1, 2), log_uniform(rng, 0.02, 0.1)])
    if KINDS[kind] != "box" and rng.random() < 0.7:
        size[1] = size[0]
    size = size.clip(THINNEST)
    roundness, dilate, taper, bend, hollow = float(KINDS[kind] != "box"), 0.0, 1.0, 0.0, 0.0
    if KINDS[kind] == "ball":
        dilate = size.min() / 2
        size = np.full(3, CORE) if look < 0.6 else (size - 2 * dilate).clip(CORE)
        return kind, np.array([*size, roundness, dilate, taper, bend, hollow])
    if KINDS[kind] == "cone":
        taper = rng.choice([0.0, rng.uniform(0, 0.7)])
    elif rng.random() < 0.2:
        taper = rng.uniform(0.3, 1.8)
    if rng.random() < 0.4:
        dilate = rng.uniform(0.02, 0.2) * size.min()
        size = size - 2 * dilate
    if rng.random() < 0.15:
        hollow = rng.uniform(0.5, 0.93)
    if rng.random() < 0.2:
        width = half_width(*(torch.tensor(x) for x in (size, dilate, taper))).item()
        bend = rng.choice([-1, 1]) * rng.uniform(0.2, 0.9) * np.arctan2(size[2] / 2, width) / (np.pi / 2)
    return kind, np.array([*size, roundness, dilate, taper, bend, hollow])


def outline(knobs, corner, along):
    wide, deep, high, roundness, dilate, taper, bend, hollow = knobs
    inner, half = min(wide, deep) / 2, high / 2
    top = (taper - 1) * inner
    open_ = hollow >= HAIRLINE and hollow * max(taper, 1) * inner > dilate
    hole = (-inner + (top + inner) * hollow, -inner * (1 - hollow)) if open_ else (-inner, -inner)
    corners = np.array([(hole[1], -half), (0, -half), (top, half), (hole[0], half)])
    sides = np.roll(corners, -1, 0) - corners
    if np.linalg.norm(sides[2]) < 1e-9:
        sides[2] = (-1, 0)
    if not open_:
        sides[3] = (0, -1)
    facing = np.unwrap(np.arctan2(-sides[:, 0], sides[:, 1]))
    parts = []
    for i in range(4 if open_ else 3):
        a, b = corners[i], corners[(i + 1) % 4]
        out = dilate * np.array([np.cos(facing[i]), np.sin(facing[i])])
        steps = np.linspace(0, 1, along if bend and i % 2 else 2)
        for crease in {-roundness * inner - out[0], -inner - out[0]}:
            if (a[0] - crease) * (b[0] - crease) < 0:
                steps = np.sort(np.append(steps, (crease - a[0]) / (b[0] - a[0])))
        parts.append((a + steps[:, None] * (b - a) + out, np.full(len(steps), facing[i]), i % 2 == 0))
        if dilate and (open_ or i < 2):
            turn = facing[i] + np.linspace(0, 1, corner) * ((facing[(i + 1) % 4] - facing[i]) % (2 * np.pi))
            parts.append((b + dilate * np.stack([np.cos(turn), np.sin(turn)], 1), turn, False))
    return parts, inner


def bent_with_normals(points, normals, knobs):
    bend = lambda x: bent(torch.tensor(x), torch.tensor(knobs)).numpy()
    first = np.cross(normals, np.eye(3)[np.abs(normals).argmin(1)])
    second = np.cross(normals, first)
    moved = bend(points)
    normals = np.cross(bend(points + 1e-5 * second) - moved, bend(points + 1e-5 * first) - moved)
    return moved, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def straight_mesh(knobs, corner, along=17):
    parts, inner = outline(knobs, corner, along)
    wide, deep, roundness = knobs[0], knobs[1], knobs[3]
    quarter = np.arange(4)[:, None]
    angle = (quarter * np.pi / 2 + np.linspace(0, np.pi / 2, corner + 1)).ravel()
    sign = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]).repeat(corner + 1, 0)
    around = np.stack([np.cos(angle), np.sin(angle)], 1)
    rounded = roundness * inner
    points, normals, uvs, faces, count = [], [], [], [], 0
    for line, facing, flat in parts:
        s, z = line.T
        radius = (rounded + s).clip(0)
        straight = np.array([wide, deep]) / 2 - rounded + (rounded + s - radius)[:, None]
        rings = sign * straight[:, None].clip(0) + around * radius[:, None, None]
        rings = np.concatenate([rings, rings[:, :1]], 1)
        n = rings.shape[1]
        if flat:
            uv = rings
        else:
            widest = rings[np.argmax(s)]
            along = np.r_[0, np.linalg.norm(np.diff(widest, axis=0), axis=1).cumsum()]
            up = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
            uv = np.stack(np.broadcast_arrays(along, up[:, None]), -1)
        points.append(np.concatenate([rings, np.broadcast_to(z[:, None, None], (*rings.shape[:2], 1))], -1).reshape(-1, 3))
        ring = np.concatenate([around, around[:1]])
        normals.append(np.stack(np.broadcast_arrays(*(np.cos(facing)[:, None] * x for x in ring.T), np.sin(facing)[:, None]), -1).reshape(-1, 3))
        uvs.append(uv.reshape(-1, 2))
        i, j = (x.ravel() for x in np.meshgrid(np.flatnonzero(np.maximum(s[1:], s[:-1]) > 1e-9 - inner), np.arange(n - 1), indexing="ij"))
        a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
        faces.append(np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]) + count)
        count += len(points[-1])
    return [np.concatenate(x) for x in (points, normals, uvs, faces)]


def mesh_of(knobs):
    corner = int(np.clip(CORNERS[1] * ((max(knobs[:3]) + 2 * knobs[4]) / ROUNDEST) ** 0.5, *CORNERS))
    points, normals, uvs, faces = straight_mesh(knobs, corner)
    if knobs[6]:
        points, normals = bent_with_normals(points, normals, knobs)
        faces = faces[:, ::-1]
    a, b, c = points[faces].transpose(1, 0, 2)
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
    return points, normals, uvs, faces


def placed(points, turn, shift):
    return points @ turn.T + shift


def gaps(points, knobs, turns, shifts):
    knobs = np.broadcast_to(np.array(knobs), (len(points), len(knobs), 8))
    shapes = Shapes(*(torch.tensor(np.array(x), dtype=torch.float32) for x in (knobs, turns, shifts, np.ones(knobs.shape[:2]))))
    return shapes.distance(torch.tensor(points, dtype=torch.float32)).min().item()


def gap(points, knobs, turns, shifts):
    return gaps(points[None], knobs, np.array(turns)[None], np.array(shifts)[None])


def turned(rng, near):
    square = Rotation.from_euler("xyz", rng.integers(0, 4, 3) * 90, degrees=True).as_matrix()
    return near @ (square if rng.random() < 0.6 else Rotation.random(random_state=rng).as_matrix())


def one_group(rng):
    scale = log_uniform(rng, *SCALES[rng.choice(len(SCALES), p=SCALE_SHARES)])
    heading = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True).as_matrix()
    shapes = []
    for _ in range(rng.integers(*IN_GROUP)):
        kind, knobs = one_shape(rng, scale * (log_uniform(rng, 0.25, 1) if shapes else 1))
        mesh = mesh_of(knobs)
        if not shapes:
            shapes.append((kind, knobs, turned(rng, heading), np.zeros(3), mesh))
            continue
        _, _, turn, shift, (points, *_) = shapes[rng.integers(len(shapes))]
        at = placed(points[rng.integers(len(points))], turn, shift)
        own = turned(rng, turn)
        shift = at - own @ mesh[0][rng.integers(len(mesh[0]))] * rng.uniform(0.5, 0.95)
        shapes.append((kind, knobs, own, shift, mesh))
    return shapes


def on_its_side(rng, knobs):
    poses, odds = trimesh.convex.convex_hull(mesh_of(knobs)[0]).compute_stable_poses()
    side = np.abs(poses[:, 2, 2]) < 0.99
    return Rotation.from_matrix(rng.choice(poses[side], p=odds[side] / odds[side].sum())[:3, :3])


def easy_shape(rng, form, lying):
    heading, up = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True), Rotation.identity()
    round_, dilate, taper, bend, hollow = float(form != "box"), 0.0, 1.0, 0.0, 0.0
    wide = rng.uniform(0.4, 1.0)
    size = np.array([wide, wide, rng.uniform(0.4, 1.2)])
    if form == "ball":
        size, dilate = np.full(3, CORE), wide / 2
    elif form == "box":
        size[1] = rng.uniform(0.4, 1.0)
        if rng.random() < 0.3:
            dilate = rng.uniform(0.04, 0.12) * size.min()
            size = size - 2 * dilate
    elif form == "rod":
        size[:2], size[2] = rng.uniform(0.2, 0.45), rng.uniform(0.7, 1.5)
    elif form == "cone":
        taper = rng.choice([0.0, rng.uniform(0.2, 0.6)])
    elif form == "disc":
        size[:2], size[2] = rng.uniform(0.7, 1.3), rng.uniform(0.1, 0.25)
    elif form == "arch":
        round_ = float(rng.random() < 0.5)
        size[:2], size[2] = rng.uniform(0.15, 0.3), rng.uniform(1.2, 1.9)
        bend, up = rng.uniform(0.5, 0.9) * np.arctan2(size[2], size[0]) / (np.pi / 2), Rotation.from_euler("y", 90, degrees=True)
    elif form == "tube":
        round_, hollow = float(rng.random() < 0.7), rng.uniform(0.6, 0.85)
    kind = {"box": "box", "ball": "ball", "cone": "cone"}.get(form, "rod" if round_ else "box")
    knobs = np.array([*size, round_, dilate, taper, bend, hollow])
    if lying and form != "ball":
        up = on_its_side(rng, knobs)
    return KINDS.index(kind), knobs, (heading * up).as_matrix()


def easy_pile(rng, seed):
    shapes = ground_and_walls(rng)
    walls, free, placed_at = len(shapes), [], []
    forms = [FORMS[seed // 5 ** i % 5] for i in range(EXACTLY)] or rng.choice(FORMS, rng.integers(*EASY_SHAPES), p=FORM_SHARES)
    for form in forms:
        lying = VARIED and (seed // 5 % 3 == 0 if EXACTLY else form != "box" and rng.random() < LYING)
        kind, knobs, turn = easy_shape(rng, form, lying)
        if VARIED and not EXACTLY:
            knobs[[0, 1, 2, 4]] *= log_uniform(rng, *SCALED)
        reach = np.linalg.norm((mesh_of(knobs)[0] @ turn.T)[:, :2], axis=1).max()
        if free and rng.random() < ON_ANOTHER:
            at, base, half = free.pop(rng.integers(len(free)))
            smaller = min(1, rng.uniform(0.7, 1) * half / reach)
            knobs[[0, 1, 2, 4]] *= smaller
        else:
            base, spread, at = 0, SPREAD, rng.normal(0, SPREAD, 2)
            while any(np.linalg.norm(at - other) < reach + wide + APART for other, wide in placed_at):
                spread *= 1.02
                at = rng.normal(0, spread, 2)
            placed_at.append((at, reach))
        mesh = mesh_of(knobs)
        heights = mesh[0] @ turn[2]
        shift = np.array([*at, base - heights.min()])
        if form in ("box", "rod", "disc") and min(knobs[:2]) / 2 > HOLDS:
            free.append((at, base + np.ptp(heights), min(knobs[:2]) / 2))
        shapes.append((kind, knobs, turn, shift, mesh))
    return shapes, np.r_[np.zeros(walls, int), 1:len(shapes) - walls + 1], touched(rng, shapes[walls:])


def touched(rng, shapes):
    return np.concatenate([placed(p[rng.integers(len(p), size=TOUCH)], turn, shift) for _, _, turn, shift, (p, *_) in shapes])


def skin(shape):
    _, _, turn, shift, (points, _, _, faces) = shape
    return placed(np.r_[points, trimesh.sample.sample_surface(trimesh.Trimesh(points, faces, process=False), SKIN, seed=0)[0]], turn, shift)


def space(one, other):
    return min(gap(skin(a), b[1][None], b[2][None], b[3][None]) for a, b in ((one, other), (other, one)))


def moved(shape, by):
    kind, knobs, turn, shift, mesh = shape
    return kind, knobs, turn, shift + by, mesh


def on_the_floor(kind, knobs, turn):
    mesh = mesh_of(knobs)
    return kind, knobs, turn, np.array([0, 0, -(mesh[0] @ turn[2]).min()]), mesh


def slid(shape, onto, way):
    shape = moved(shape, 4 * way)
    for _ in range(10 * DROPS):
        between = space(shape, onto)
        if between < JOINED / 2:
            return shape
        shape = moved(shape, -between * way)
    return None


# one shape stuck to another: on its top, or to its side off the floor, a little or partly in it
def stuck_to(rng, onto):
    _, onto_knobs, turn, middle, _ = onto
    form = rng.choice(FORMS, p=FORM_SHARES)
    kind, knobs, own = easy_shape(rng, form, False)
    knobs[[0, 1, 2, 4]] *= log_uniform(rng, 0.25, 1)
    round_top = onto_knobs[4] > onto_knobs[2] or onto_knobs[5] == 0
    on_top = rng.random() < 0.5
    if on_top:
        way, aside = turn[:, 2], turn[:, :2] @ rng.uniform(-0.2, 0.2, 2) * onto_knobs[:2].min()
        own = turn if round_top else Rotation.random(random_state=rng).as_matrix()
    else:
        around = rng.integers(4) * 90 if onto_knobs[3] == 0 else rng.uniform(0, 360)
        out = turn @ Rotation.from_euler("z", around, degrees=True).as_matrix()
        way, aside = out[:, 0], turn[:, 2] * rng.uniform(-0.3, 0.45) * onto_knobs[2]
        own = out @ Rotation.from_euler("y", 90 * rng.integers(2), degrees=True).as_matrix()
    new = slid((kind, knobs, own, middle + aside, mesh_of(knobs)), onto, way)
    if new is None or not on_top and abs(skin(new)[:, 2].min() - skin(onto)[:, 2].min()) < 0.1:
        return None
    flat = not on_top and "ball" not in (KINDS[kind], KINDS[onto[0]])
    deep = rng.uniform(*FLUSH) if flat and rng.random() < 0.5 else rng.uniform(*SUNK) * min(np.ptp(skin(one) @ way) for one in (new, onto))
    return moved(new, -deep * way)


# one shape only standing on another's flat top, or beside it on the floor, touching it
def left_by(rng, onto):
    kind, onto_knobs, turn, middle, _ = onto
    form = rng.choice(FORMS, p=FORM_SHARES)
    half, top = min(onto_knobs[:2]) / 2, skin(onto)[:, 2].max()
    if KINDS[kind] in ("box", "rod") and turn[2, 2] > 0.99 and half > HOLDS and rng.random() < 0.6:
        kind, knobs, own = easy_shape(rng, form, False)
        reach = np.linalg.norm(mesh_of(knobs)[0][:, :2], axis=1).max()
        knobs[[0, 1, 2, 4]] *= min(1, rng.uniform(0.6, 0.9) * half / reach)
        return moved(on_the_floor(kind, knobs, own), [*middle[:2], top])
    if skin(onto)[:, 2].min() > JOINED:
        return None
    angle = rng.uniform(0, 2 * np.pi)
    shape = on_the_floor(*easy_shape(rng, form, form not in FLAT_FORMS and rng.random() < LYING))
    return slid(moved(shape, [*middle[:2], 0]), onto, np.array([np.cos(angle), np.sin(angle), 0]))


def facing(way):
    return Rotation.align_vectors([way], [[0, 0, 1]])[0].as_matrix()


def dip(across, curve):
    return curve - np.sqrt(max(curve ** 2 - (across / 2) ** 2, 0))


# the same part once or more, its end in the middle of a face of another or evenly set on it, of a size that suits the face
def lined_up(rng, onto, most):
    kind, onto_knobs, turn, middle, _ = onto
    kind, outer = KINDS[kind], onto_knobs[:3] + 2 * onto_knobs[4]
    axis, side = rng.choice(3, p=(0.2, 0.2, 0.6)), rng.choice((-1, 1))
    curve = outer[0] / 2 if kind == "ball" or kind == "rod" and axis < 2 else 0
    wide, tall = np.delete(outer, axis) * (onto_knobs[5] if kind == "cone" and side > 0 else 1)
    if kind == "cone" and axis < 2 or min(wide, tall) < 2 * SMALLEST:
        return []
    count = rng.integers(2, most + 1) if most > 1 and rng.random() < AGAIN else 1
    across = count == 2 and (kind == "ball" or rng.random() < 0.5)
    if across and kind == "cone" or count > 1 and not across and (kind == "ball" or count == 3 and axis < 2):
        return []
    form = rng.choice(FORMS, p=FORM_SHARES)
    new_kind, knobs, _ = easy_shape(rng, form, False)
    own_width = knobs[:2].max() + 2 * knobs[4]
    beside = count > 1 and not across
    suits = SUITS[0] if beside or curve else SUITS[2] if min(wide, tall) < 0.4 and rng.random() < 0.6 else SUITS[rng.integers(2)]
    width = rng.uniform(*suits) * min(wide, tall) * (0.7 if beside else 1)
    if width < SMALLEST:
        return []
    knobs[[0, 1, 2, 4]] *= width / own_width
    if form == "box" and suits == SUITS[1]:
        knobs[:2] = np.delete(outer, axis)[::-1 if axis == 1 else 1] * width / min(wide, tall) - 2 * knobs[4]
    long = knobs[2] + 2 * knobs[4]
    end = 0 if form == "ball" else width * (2 ** 0.5 if form == "box" and kind == "ball" else 1)
    deep = rng.uniform(*HOLD) + (dip(end, curve) if curve else 0) + (rng.uniform(0.08, 0.2) * width if form == "ball" else 0)
    if deep > long / 3:
        return []
    over, spots = rng.choice((1, -1)) if form == "cone" and knobs[5] else 1, []
    out = (np.array([wide, tall]) / 2 - width / 2) * rng.uniform(0.7, 0.95)
    for i in range(count):
        way, aside = np.zeros(3), np.zeros(3)
        way[axis] = side * (-1) ** i if across else side
        if beside and count == 2:
            aside[np.delete(range(3), axis)[1 if curve else np.argmax([wide, tall])]] = (-1) ** i * (out[1] if curve else out.max())
        elif beside:
            aside[:2] = out.min() * np.array([np.cos(i * 2 * np.pi / count), np.sin(i * 2 * np.pi / count)])
        spots.append((new_kind, knobs, turn @ facing(over * way), middle + turn @ (aside + way * (outer[axis] / 2 + long / 2 - deep)), mesh_of(knobs)))
    return spots


def thing(rng, stuck):
    neat, count = stuck and rng.random() < NEAT, rng.integers(2, 5)
    while True:
        form = rng.choice(FORMS, p=FORM_SHARES)
        kind, knobs, turn = easy_shape(rng, form, not stuck and form not in FLAT_FORMS and rng.random() < LYING)
        shapes = [on_the_floor(kind, knobs, facing([1, 0, 0]) if neat and rng.random() < LYING else np.eye(3) if neat else turn)]
        for _ in range(DROPS):
            if len(shapes) == count:
                break
            near = rng.integers(len(shapes))
            new = lined_up(rng, shapes[near], count - len(shapes)) if neat else [(stuck_to if stuck else left_by)(rng, shapes[near])]
            others = [shape for i, shape in enumerate(shapes) if i != near]
            if new and new[0] and all(space(one, other) > FREE_OF for i, one in enumerate(new) for other in others + new[:i]):
                shapes += new
        shapes = stood(rng, shapes, neat) if stuck else shapes
        if shapes and len(shapes) == count:
            return shapes


# the steady way to stand that is nearest to how it was made: its weight well inside what touches the floor
def stood(rng, shapes, upright):
    solid = trimesh.convex.convex_hull(np.concatenate([placed(mesh[0], turn, shift) for _, _, turn, shift, mesh in shapes]))
    for up in sorted(solid.compute_stable_poses()[0][:, :3, :3], key=lambda up: -up[2, 2]):
        points = (solid.vertices - solid.center_mass) @ up.T
        low = points[:, 2].min()
        foot = points[points[:, 2] < low + 0.01, :2]
        if upright and up[2, 2] < 0.98:
            return None
        if len(foot) > 2 and np.ptp(foot, 0).min() > JOINED and -ConvexHull(foot, qhull_options="QJ").equations[:, 2].max() > STEADY * np.ptp(points[:, 2]):
            up = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True).as_matrix() @ up
            return [(kind, knobs, up @ turn, up @ (shift - solid.center_mass) - [0, 0, low], mesh) for kind, knobs, turn, shift, mesh in shapes]
    return None


def compound_pile(rng):
    stuck = rng.random(1 + rng.choice(2, p=THINGS_SHARES)) < STUCK
    things = [thing(rng, one) for one in stuck]
    joined = sum(map(len, things))
    for form in rng.choice(FORMS, min(joined + rng.integers(-1, 2), MOST_IN_PILE - joined), p=FORM_SHARES):
        kind, knobs, turn = easy_shape(rng, form, form not in FLAT_FORMS and rng.random() < LYING)
        knobs[[0, 1, 2, 4]] *= log_uniform(rng, *SCALED)
        things.append([on_the_floor(kind, knobs, turn)])
        stuck = np.append(stuck, True)
    return set_apart(rng, things, stuck)


def set_apart(rng, things, stuck):
    shapes, group, placed_at = ground_and_walls(rng), [0], []
    for i in rng.permutation(len(things)):
        flat = np.concatenate([skin(shape)[:, :2] for shape in things[i]])
        middle = (flat.min(0) + flat.max(0)) / 2
        reach, spread, at = np.linalg.norm(flat - middle, axis=1).max(), SPREAD, rng.normal(0, SPREAD, 2)
        while any(np.linalg.norm(at - other) < reach + wide + APART for other, wide in placed_at):
            spread *= 1.02
            at = rng.normal(0, spread, 2)
        placed_at.append((at, reach))
        shapes += [moved(shape, [*(at - middle), 0]) for shape in things[i]]
        group += [max(group) + 1] * len(things[i]) if stuck[i] else range(max(group) + 1, max(group) + 1 + len(things[i]))
    return shapes, np.array(group), touched(rng, shapes[1:])


def scans_pile(rng, seed):
    things = [[one] for one in some_things(rng, seed, "unseen" if seed in HELD_OUT else "taught")]
    return set_apart(rng, things, np.ones(len(things), bool))


# a street along the pile: buildings and low walls in a row on both sides, poles before them, each its own shape
def street(rng, near):
    heading = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True).as_matrix()
    aside = np.abs(np.concatenate([skin(shape) for shape in near]) @ heading[:, 1]).max()
    shapes = []

    def stand(kind, knobs, along, across):
        kind, knobs, turn, shift, mesh = on_the_floor(KINDS.index(kind), np.array([*knobs, float(kind == "rod"), 0, rng.uniform(0.5, 1) if kind == "rod" else 1, 0, 0]), heading)
        shapes.append((kind, knobs, turn, shift + heading @ [along, across, 0], mesh))

    for side in (-1, 1):
        front, (start, end) = max(log_uniform(rng, *FACADES), aside + POLE_BEFORE[1] + 1), rng.uniform(*STREET, 2) * (-1, 1)
        along = start
        while along < end:
            long, deep, high = (log_uniform(rng, *limits) for limits in (LOW_WALL if rng.random() < WALL_SHARE else BUILDING))
            stand("box", (long, deep, high), along + long / 2, side * (front + rng.uniform(0, 1) + deep / 2))
            along += long + max(rng.uniform(-BETWEEN, BETWEEN), 0)
        along = start + rng.uniform(*POLES_APART)
        thick, high, before = log_uniform(rng, *POLES[0]), log_uniform(rng, *POLES[1]), rng.uniform(*POLE_BEFORE)
        while along < end:
            stand("rod", (thick, thick, high), along, side * (front - before))
            along += rng.uniform(*POLES_APART)
    return shapes


def road(rng):
    radius = rng.uniform(*ROAD)
    return on_the_floor(KINDS.index("rod"), np.array([2 * radius, 2 * radius, 1, 1, 0, 1, 0, 0]), np.eye(3))


def with_a_street(rng, shapes, group, points):
    far = street(rng, shapes[1:])
    return [moved(road(rng), [0, 0, -1]), *shapes[1:], *far], np.r_[group, group.max() + 1 + np.arange(len(far))], points


def boxes_apart(shapes):
    corners = [skin(shape) for shape in shapes]
    low, high = np.array([c.min(0) for c in corners]), np.array([c.max(0) for c in corners])
    return (np.maximum(low[:, None] - high, low - high[:, None])).max(-1)


def touching(shapes, group):
    apart = boxes_apart(shapes)
    pairs = np.array([(i, j) for i, j in itertools.combinations(range(len(shapes)), 2) if apart[i, j] < APART and space(shapes[i], shapes[j]) < JOINED])
    return dict(pairs=pairs, stuck=group[pairs[:, 0]] == group[pairs[:, 1]])


def ground_and_walls(rng):
    radius, still = log_uniform(rng, 10, 30), np.eye(3)
    knobs = np.array([2 * radius, 2 * radius, 1, 1, 0, 1, 0, 0])
    shapes = [(KINDS.index("rod"), knobs, still, np.array([0, 0, -0.5]), mesh_of(knobs))]
    turn, high = rng.uniform(0, 90), rng.uniform(2.2, 5)
    for side in rng.permutation(4)[:rng.integers(1, 5) if rng.random() < WALLED else 0]:
        away, thick = rng.uniform(4, 7), rng.uniform(0.08, 0.3)
        knobs = np.array([thick, 15, high, 0, 0, 1, 0, 0])
        turned_ = Rotation.from_euler("z", turn + side * 90, degrees=True).as_matrix()
        shapes.append((KINDS.index("box"), knobs, turned_, turned_ @ [away + thick / 2, 0, high / 2 - 0.05], mesh_of(knobs)))
    return shapes


def pile(rng, sink):
    shapes = ground_and_walls(rng)
    centres = rng.uniform(-1.2, 1.2, (rng.integers(1, 4), 2))
    group = [0] * len(shapes)
    touching = [np.zeros((len(shapes), TOUCH, 3))]
    reach = np.full(len(shapes), np.inf)
    for g in range(1, rng.integers(*GROUPS) + 1):
        new = one_group(rng)
        if len(shapes) + len(new) > MOST_SHAPES:
            break
        points = np.stack([placed(p[rng.integers(len(p), size=TOUCH)], turn, shift) for _, _, turn, shift, (p, *_) in new])
        at = rng.choice(centres) + rng.normal(0, 0.5, 2) if rng.random() < 0.7 else rng.uniform(-3, 3, 2)
        lift = np.array([*at, 6 - points[..., 2].min()])
        _, knobs, turns, shifts, _ = zip(*new)
        wide = np.linalg.norm(points[..., :2], axis=-1).max()
        below = np.flatnonzero(np.linalg.norm(np.array([s[3][:2] for s in shapes]) - at, axis=1) < reach + wide)
        _, near_knobs, near_turns, near_shifts, _ = zip(*[shapes[i] for i in below])
        there = np.concatenate(touching)[below[below >= group.count(0)]].reshape(-1, 3)
        for _ in range(DROPS):
            space = gap(points.reshape(-1, 3) + lift, near_knobs, near_turns, near_shifts)
            if len(there):
                space = min(space, gap(there - lift, knobs, turns, shifts))
            lift[2] -= space
            if space < RESTING:
                break
        lift[2] -= rng.uniform(0, sink) * np.ptp(points[..., 2])
        reach = np.append(reach, [np.linalg.norm(p[:, :2] - s[:2], axis=1).max() for p, s in zip(points, shifts)])
        shapes += [(k, a, turn, shift + lift, m) for k, a, turn, shift, m in new]
        group += [g] * len(new)
        touching.append(points + lift)
    return shapes, np.array(group), np.concatenate(touching[1:]).reshape(-1, 3)


def pieces_of(knobs):
    points = straight_mesh(knobs, 4)[0].reshape(-1, 21, 3)
    columns = [np.arange(21)]
    if knobs[7] and min(knobs[:2]) / 2 * (1 - knobs[7]) > CORE:
        columns = [c for q in range(0, 20, 5) for c in (np.arange(q, q + 3), np.arange(q + 2, q + 5), np.arange(q + 4, q + 6))]
    cuts = np.r_[-np.inf, knobs[2] * np.array([-0.25, 0, 0.25]), np.inf] if knobs[6] else (-np.inf, np.inf)
    near = knobs[2] / 100
    pieces = []
    for some in columns:
        part = points[:, some].reshape(-1, 3)
        for low, high in itertools.pairwise(cuts):
            piece = part[(part[:, 2] >= low - near) & (part[:, 2] <= high + near)]
            if knobs[6]:
                piece = bent(torch.tensor(piece), torch.tensor(knobs)).numpy()
            if np.linalg.svd(piece - piece.mean(0), compute_uv=False)[-1] > FLAT * len(piece) ** 0.5:
                pieces.append(piece)
    return pieces


def body_of(rng, shapes):
    middle = np.mean([shift for _, _, _, shift, _ in shapes], 0)
    pieces = tuple(placed(p, turn, shift - middle) for _, knobs, turn, shift, _ in shapes for p in pieces_of(knobs))
    solid = trimesh.util.concatenate([trimesh.convex.convex_hull(p) for p in pieces])
    solid.density = log_uniform(rng, *DENSITY)
    at = np.eye(4)
    at[:3, 3] = middle
    return still_body(pieces, solid.mass, solid.moment_inertia, solid.center_mass, drawn_from(rng, FRICTION), rng.uniform(*BOUNCE), rng.uniform(*ROLLING), rng.uniform(*SPINNING), at)


def carried(poses, start, turns, shifts, group):
    poses, start = (np.concatenate([np.broadcast_to(np.eye(4), (*x.shape[:-3], 1, 4, 4)), x], -3) for x in (poses, start))
    turn, at = poses[..., group, :3, :3], poses[..., :3, 3][..., group, :]
    return turn @ turns, (turn @ (shifts - start[group, :3, 3])[..., None])[..., 0] + at


def thrown(rng, body, others, there, slower):
    corners = np.concatenate(body.pieces)
    while True:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        pose[:2, 3] = rng.uniform(-FROM, FROM, 2)
        pose[2, 3] = rng.uniform(*HIGH) * (rng.random() < 0.6) + 0.01 - (corners @ pose[2, :3]).min()
        if gap(placed(corners, pose[:3, :3], pose[:3, 3]), *others) > 0 and np.linalg.norm(there - pose[:3, 3], axis=-1).min() > np.linalg.norm(corners, axis=1).min():
            break
    speed = np.array([*(rng.uniform(-TOWARDS, TOWARDS, 2) - pose[:2, 3]) * rng.uniform(0.3, 1), 0])
    return replace(body, pose=pose, centre_speed=speed / slower, spin=rng.normal(0, 2, 3) / slower)


def tossed(rng, body, others, size):
    corners, pose = np.concatenate(body.pieces), np.eye(4)
    while gap(placed(corners, pose[:3, :3], pose[:3, 3]), *others) <= 0 or (corners @ pose[2, :3]).min() + pose[2, 3] <= 0:
        pose[:3, :3], pose[:3, 3] = Rotation.random(random_state=rng).as_matrix(), rng.uniform(*TOSSED_FROM) / size
    return replace(body, pose=pose, centre_speed=np.array([*rng.uniform(-TOSSED_ABOUT, TOSSED_ABOUT, 2) / size - pose[:2, 3], 0]))


def pushed(rng, body, onto, floor_friction, size):
    turn, centre = body.pose[:3, :3], body.pose[:3, :3] @ body.centre_of_mass + body.pose[:3, 3]
    speed, _ = slide_speed(body, floor_friction, centre * size, onto * size, ARRIVES, rng)
    speed = speed * [1, 1, 0] / size
    heights = np.concatenate(body.pieces) @ turn[2] + body.pose[2, 3]
    at = np.array([0, 0, rng.uniform(heights.min(), heights.max()) - centre[2]])
    return replace(body, centre_speed=speed, spin=np.linalg.solve(turn @ body.inertia_about_centre @ turn.T, body.mass * np.cross(at, speed)))


def longest_side(body):
    return np.ptp(np.concatenate(body.pieces), 0).max()


def inside_another(sim, bodies, i):
    model, data = sim.model, sim.data
    for joint, b in enumerate(bodies):
        data.qpos[7 * joint:7 * joint + 7] = [*b.pose[:3, 3], *np.roll(Rotation.from_matrix(b.pose[:3, :3]).as_quat(), 1)]
    mj.mj_fwdPosition(model, data)
    return ((sim.geom_owner[data.contact.geom] == i + 1).any(1) & (data.contact.dist < 0)).any()


def touching_groups(shapes, group):
    near = np.eye(len(shapes), dtype=bool)
    for g in range(1, group.max() + 1):
        some = np.flatnonzero(group == g)
        _, knobs, turns, shifts, _ = zip(*[shapes[i] for i in some])
        for i, j in itertools.permutations(range(len(some)), 2):
            near[some[i], some[j]] = gap(placed(shapes[some[i]][4][0], turns[i], shifts[i]), knobs[j:j + 1], turns[j:j + 1], shifts[j:j + 1]) < JOINED
    walls = (group == 0).sum()
    return np.r_[group[:walls], connected_components(near[walls:, walls:], directed=False)[1] + 1]


def played(rng, shapes, group, size):
    walls, count = (group == 0).sum(), group.max()
    bodies = [body_of(rng, [s for s, g in zip(shapes, group) if g == i]) for i in range(1, count + 1)]
    size = log_uniform(rng, *THING) / np.median([longest_side(b) for b in bodies]) if MOVES else size
    knobs, turns, shifts = (np.array([s[i] for s in shapes]) for i in (1, 2, 3))
    start = np.array([b.pose for b in bodies])
    world = replace(new_world(rng, bodies), fps=FPS, hull_points=HULL, still_pieces=tuple(placed(s[4][0], s[2], s[3]) for s in shapes[1:walls]))
    sizes = np.array([np.linalg.norm(np.concatenate(b.pieces), axis=1).max() for b in bodies])
    moving = rng.choice(count, min(rng.integers(*THROWN), (count + 1) // 2 if MOVES else count), replace=False, p=sizes / sizes.sum())
    flying = moving[rng.random(len(moving)) < TOSSED] if MOVES else moving
    aside = np.zeros((count, 4, 4))
    aside[flying, 0, 3] = 50 + 10 * flying
    sim = Simulator(world)
    sim.model.opt.timestep, sim.substeps = sim.model.opt.timestep * COARSER, sim.substeps // COARSER
    air = sim.model.opt.density, sim.model.opt.viscosity
    sim.model.opt.density, sim.model.opt.viscosity = THICK_AIR
    rest = sim.play(replace(world, bodies=tuple(replace(b, bounce=0.0, pose=b.pose + a) for b, a in zip(bodies, aside))), SETTLING)[-1]
    sim.model.opt.density, sim.model.opt.viscosity = air
    bodies = [replace(b, pose=p) for b, p in zip(bodies, rest)]
    for i in flying:
        now = carried(np.array([b.pose for b in bodies]), start, turns, shifts, group)
        others = group != i + 1
        resting = bodies[i]
        while bodies[i] is resting or inside_another(sim, bodies, i):
            there = (knobs[others], *(x[others] for x in now))
            bodies[i] = tossed(rng, resting, there, size) if MOVES else thrown(rng, resting, there, now[1][walls:][others[walls:]], size ** 0.5)
    for i in np.setdiff1d(moving, flying):
        onto = rng.choice(np.delete(np.arange(count), i)) if count > 1 else i
        bodies[i] = pushed(rng, bodies[i], bodies[onto].pose[:3, 3] if count > 1 else np.zeros(3), world.floor_friction, size)
    return *carried(sim.play(replace(world, bodies=tuple(bodies), gravity=world.gravity / size), FRAMES), start, turns, shifts, group), size


def path_of(rng, target, share, nearer):
    height, length = rng.uniform(*HEIGHT), rng.uniform(0.4, 2.6)
    target = np.array([*target[:2], min(target[2], height - 0.1)])
    angle, reach = rng.uniform(0, 2 * np.pi), rng.uniform(*REACH) * nearer
    if rng.random() < 0.6:
        angles = angle + rng.choice([-1, 1]) * length / reach * share
        eye = np.stack([target[0] + reach * np.cos(angles), target[1] + reach * np.sin(angles), np.full(FRAMES, height)], 1)
        return eye, target + share[:, None] * rng.normal(0, 0.4, 3)
    start = np.array([target[0] + reach * np.cos(angle), target[1] + reach * np.sin(angle), height])
    ahead = (target - start) * [1, 1, 0]
    side = min_jerk(share)[:, None] * np.cross(ahead, [0, 0, 1]) * rng.uniform(-0.4, 0.4)
    return start + share[:, None] * length * ahead / np.linalg.norm(ahead), target + ahead + side


def full(points, eye, look, fov):
    x, y, z = look @ (points - eye).T
    ahead = z > NEAREST
    cells = np.stack([x[ahead], y[ahead]]) / (z[ahead] * np.tan(np.radians(fov) / 2)) * CELLS / 2 + CELLS / 2
    inside = ((cells >= 0) & (cells < CELLS)).all(0)
    if EASY and (ahead if COMPOUND else inside).sum() < len(points):
        return False
    across, down = cells[:, inside].astype(int)
    return np.bincount(across * CELLS + down, minlength=CELLS ** 2).astype(bool).mean() > CELLS_COVERED


def brought(rng, eye, aim, points, fov, share):
    middle, wide, far = (points.min(0) + points.max(0)) / 2, np.tan(np.radians(fov) / 2), 4.0
    around, lift, place = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(*LIFTS)), rng.uniform(-1, 1, 2) if EXACTLY else np.zeros(2)
    away = np.array([np.cos(lift) * np.cos(around), np.cos(lift) * np.sin(around), np.sin(lift)])
    for _ in range(6):
        start = middle + far * away
        goal = middle - far * wide * place @ looking(start, middle)[:2]
        x, y, z = looking(start, goal) @ (points - start).T
        flat = np.stack([x, y], 1) / np.maximum(z, NEAREST)[:, None] / wide
        far *= (ConvexHull(flat).volume / 4 / share) ** 0.5
    if not EXACTLY:
        room = np.sort([-1 - flat.min(0), 1 - flat.max(0)], 0)
        place = rng.uniform(*room)
        if COMPOUND and rng.random() < CUT:
            side, axis = rng.integers(2, size=2)
            place[axis] = room[side, axis] + (2 * side - 1) * rng.uniform(*CUT_BY)
        goal = middle - np.linalg.norm(middle - start) * wide * place @ looking(start, middle)[:2]
    return eye - eye[0] + start, aim - aim[0] + goal


def views(rng, knobs, turns, shifts, targets, points, fov, share_seen):
    share = np.arange(FRAMES) / (FRAMES - 1)
    turn, move, _ = real_shake(rng, np.arange(FRAMES) / FPS)
    shake = Rotation.from_rotvec(turn).as_matrix()
    nearer = min(1, np.tan(np.pi / 8) / np.tan(np.radians(fov) / 2))
    for _ in range(PATHS):
        eye, aim = path_of(rng, shifts[FRAMES // 2, rng.choice(targets)] * [1, 1, 0.7], share, nearer)
        if VARIED:
            eye, aim = brought(rng, eye, aim, points[:FRAMES // 2 + 1:FRAMES // 2].reshape(-1, 3) if MOVES else points[0], fov, share_seen)
        if not all(full(points[i], eye[i], looking(eye[i], aim[i]), fov) for i in CHECKED):
            continue
        looks = np.stack([looking(e, a) for e, a in zip(eye, aim)])
        eye = eye + np.einsum("nji,nj->ni", looks, move)
        if gaps(eye[:, None], knobs, turns, shifts) > CLEAR:
            yield eye, np.einsum("nji,njk->nik", shake, looks)


def natural(rng):
    warm = rng.random() < 0.7
    hue, strongest = (rng.normal(28, 12), 0.45) if warm else (rng.uniform(0, 360), 0.25)
    colour = np.array([[[hue % 360, rng.uniform(0.03, strongest), rng.uniform(0.3, 0.8)]]], np.float32)
    return cv2.cvtColor(colour, cv2.COLOR_HSV2RGB)[0, 0] * 255


def plain(colour):
    return np.tile(colour, (8, 8, 1)).astype(np.uint8)


def pattern(kind, colours, noise, bands):
    if kind == "stripes":
        y, x = np.mgrid[:CROP, :CROP].astype(np.float32) / CROP
        noise = 0.85 * (np.sin((x + 0.15 * noise) * 2 * np.pi * bands) > 0) + 0.15 * noise
    if kind == "checks":
        noise = 0.85 * ((np.indices((CROP, CROP)) // (CROP // 8)).sum(0) % 2) + 0.15 * noise
    return cv2.merge([(b + noise * (a - b)).astype(np.uint8) for a, b in zip(*colours.astype(np.float32))])


def picked(rng, pictures):
    return pictures[rng.integers(len(pictures))]


def wild_paint(rng, looks):
    kind = rng.choice(["plain", "noise", "stripes", "checks", "label"], p=[0.1, 0.1, 0.1, 0.1, 0.6])
    if kind == "plain":
        return plain(rng.uniform(0, 255, 3))
    if kind == "label":
        image = tinted(picked(rng, looks["label"]), rng.uniform(0.6, 1.15, 3))
    else:
        image = pattern(kind, rng.uniform(0, 255, (2, 3)), picked(rng, looks["noise"]), rng.integers(1, 9))
    image = np.concatenate([image, image[:, ::-1]], 1)
    return np.concatenate([image, image[::-1]], 0)


def calm_paint(rng, looks, kind):
    if kind == "plain":
        return plain(natural(rng))
    image = picked(rng, looks[kind])
    if kind in ("cloth", "painted") or kind != "floor" and rng.random() < 0.15:
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return tinted(cv2.merge([grey] * 3), natural(rng) / grey.mean())
    return tinted(image, min(rng.uniform(80, 170) / image.mean(), 2) * (1 + rng.uniform(-0.06, 0.06) * np.array([1, 0, -1])))


# a floor's picture as large as the floor, two pictures in patches, so that no spot looks like another
def never_repeating(rng, pictures, span, tile):
    one, other = (cv2.resize(np.tile(picture, (n, n, 1)), (FLOOR_PIXELS, FLOOR_PIXELS), interpolation=cv2.INTER_AREA)
                  for picture, n in zip(pictures, np.ceil(span / tile / np.array([1, rng.uniform(0.6, 0.9)])).astype(int)))
    patches = sum(cv2.resize(rng.random((n, n), dtype=np.float32), (FLOOR_PIXELS, FLOOR_PIXELS), interpolation=cv2.INTER_CUBIC) / n ** 0.5
                  for n in np.ceil(span / np.array(FLOOR_PATCHES)).astype(int))
    share = ((patches - np.median(patches)) / patches.std() * 3 + 0.5).clip(0, 1)[..., None]
    return (one * (1 - share) + other * share).astype(np.uint8)


def banded(rng):
    base, other = natural(rng), natural(rng)
    while np.abs(base - other).max() < TOLD_APART:
        other = natural(rng)
    low, high = rng.uniform(0.25, 0.5), rng.uniform(0.6, 1.2)
    rows = np.arange(CROP) / CROP
    return np.tile(np.where(((rows > low) & (rows < high))[:, None], other, base)[:, None], (1, 8, 1)).astype(np.uint8)


# two like parts across a third, in one line: in one colour they would be one part going through it
def goes_through(shapes):
    for (kind, knobs, turn, shift, _), (other_kind, other_knobs, _, other_shift, _) in itertools.combinations(shapes, 2):
        apart = other_shift - shift
        if kind == other_kind and KINDS[kind] in ("box", "rod") and np.allclose(knobs, other_knobs) and abs(turn[:, 2] @ apart) > 0.99 * np.linalg.norm(apart):
            return True
    return False


def is_far(knobs):
    return FAR and knobs[:3].max() > BIG


def windows(rng, looks):
    image = np.ascontiguousarray(cv2.resize(calm_paint(rng, looks, rng.choice(FAR_LOOKS[2:])), (CROP, CROP)))
    side, glass, frame = CROP // 2, plain(rng.uniform(25, 90) * (1 + rng.uniform(-0.2, 0.2) * np.array([-1, 0, 1])))[0, 0].tolist(), natural(rng).tolist()
    wide, high = (int(rng.uniform(*limits) * side / 2) for limits in PANE)
    for x, y in itertools.product((side // 2, side // 2 + side), repeat=2):
        cv2.rectangle(image, (x - wide - 4, y - high - 4), (x + wide + 4, y + high + 4), frame, -1)
        cv2.rectangle(image, (x - wide, y - high), (x + wide, y + high), glass, -1)
    return image


# which shape's look each one wears: touching ones sometimes all the same, stuck or not; and which single ones have a band
def worn(rng, shapes, group):
    pairs = touching(shapes, group)["pairs"]
    a, b = pairs[pairs[:, 0] > 0].T
    looks_of, with_band = np.arange(len(shapes)), np.zeros(len(shapes), bool)
    of_thing = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=[len(shapes)] * 2))[1]
    for one in range(1, of_thing.max() + 1):
        parts = np.flatnonzero(of_thing == one)
        if len(parts) == 1:
            with_band[parts] = rng.random() < BANDED and not is_far(shapes[parts[0]][1])
        elif not is_far(shapes[parts[0]][1]) and rng.random() < (STUCK_ALIKE if np.ptp(group[parts]) == 0 else LOOSE_ALIKE) and not goes_through([shapes[i] for i in parts]):
            looks_of[parts] = parts[0]
    return looks_of, with_band


def tinted(image, tint):
    return cv2.merge([cv2.convertScaleAbs(c, alpha=t) for c, t in zip(cv2.split(image), tint)])


def noise_field(rng):
    noise = sum(cv2.resize(rng.random((n, n), dtype=np.float32), (CROP, CROP), interpolation=cv2.INTER_CUBIC) / n ** 0.5 for n in (3, 6, 12, 24, 48, 96))
    return (noise - noise.min()) / np.ptp(noise)


@functools.cache
def sky_map(height, width):
    size = SKY // 2
    b, a = np.meshgrid(*[(np.arange(size) + 0.5) / size * 2 - 1] * 2, indexing="ij")
    one = np.ones_like(a)
    ways = np.stack([np.stack(f, -1) for f in ((one, -b, -a), (-one, -b, a), (a, one, b), (a, -one, -b), (a, -b, one), (-a, -b, -one))])
    ways = ways.reshape(-1, size, 3) / np.linalg.norm(ways.reshape(-1, size, 3), axis=-1, keepdims=True)
    across = (np.arctan2(ways[..., 0], ways[..., 2]) / (2 * np.pi) % 1) * width
    down = np.arccos(ways[..., 1].clip(-1, 1)) / np.pi * height
    return across.astype(np.float32), down.astype(np.float32)


def sky_box(rng, sky):
    turned_ = np.roll(sky, rng.integers(sky.shape[1]), 1)
    return cv2.remap(turned_, *sky_map(*sky.shape[:2]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def texture(spec, name, image, kind):
    made = spec.add_texture(name=name, type=kind, height=image.shape[0], width=image.shape[1], nchannel=3)
    made.data = image.tobytes()


def lights(rng, spec):
    warmth = lambda: 1 + rng.uniform(-0.1, 0.1) * np.array([1, 0, -1])
    ambient, bulbs = rng.uniform(0.4, 0.65), rng.integers(BULBS)
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [ambient] * 3, [0] * 3, [0] * 3
    around, up = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(30, 80))
    way = np.array([np.cos(around) * np.cos(up), np.sin(around) * np.cos(up), np.sin(up)])
    sun, spread = rng.uniform(0.35, 0.75) * warmth(), rng.uniform(0.005, 0.03)
    for _ in range(SUNS):
        near = way + rng.normal(0, spread, 3)
        spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=(SUN_AWAY if FAR else 20) * near, dir=-near, diffuse=sun / SUNS, specular=[0.3 / SUNS] * 3, castshadow=True)
    for _ in range(bulbs):
        at = np.array([*rng.uniform(-4, 4, 2), rng.uniform(2.5, 5)])
        spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_SPOT, pos=at, dir=[0, 0, -1], cutoff=80, exponent=1, attenuation=[1, 0, 0.05],
                                 diffuse=rng.uniform(0.2, 0.5) / bulbs * warmth(), specular=[0.1] * 3, castshadow=True)


def built(rng, shapes, group, looks):
    spec = mj.MjSpec()
    spec.visual.global_.offwidth = spec.visual.global_.offheight = FINER * LABELS
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 4096, 0
    spec.visual.map.znear, spec.visual.map.zfar, spec.visual.map.shadowclip = 0.005, 10, 1
    spec.stat.extent, spec.stat.center = SIGHT if FAR else 8, [0, 0, 0]
    texture(spec, "sky", sky_box(rng, picked(rng, looks["skies"])), mj.mjtTexture.mjTEXTURE_SKYBOX)
    lights(rng, spec)
    wild, walls = rng.random() < WILD, (group == 0).sum()
    alike = rng.random() < ALIKE
    shared = (rng.random(group.max() + 1) < (1 if alike else SHARED)) & (np.arange(group.max() + 1) > 0)
    looks_like = 1 + (group - 1) % (rng.integers(*FEW_LOOKS) if alike else group.max())
    looks_of, with_band = worn(rng, shapes, group) if COMPOUND and not SCANS else (np.where(shared[group], [np.argmax(group == g) for g in looks_like], np.arange(len(shapes))), np.zeros(len(shapes), bool))
    tiles = {}
    for i, (scan, knobs, turn, shift, (points, normals, uvs, faces)) in enumerate(shapes):
        name, paint = f"shape{i}", f"shape{looks_of[i]}"
        if paint == name:
            building = is_far(knobs) and knobs[2] > LOW_WALL[2][1] and knobs[3] == 0
            kind = "floor" if i == 0 else rng.choice(WALLS) if i < walls else rng.choice(FAR_LOOKS, p=FAR_SHARES) if building else rng.choice(BLOCKS, p=BLOCK_SHARES)
            texture(spec, name, picture(scan) if isinstance(scan, str) else banded(rng) if with_band[i] else windows(rng, looks) if kind == "windows" else wild_paint(rng, looks) if wild else calm_paint(rng, looks, kind), mj.mjtTexture.mjTEXTURE_2D)
            material = spec.add_material(name=name, specular=rng.uniform(0, SCAN_SHINE if isinstance(scan, str) else SHINE) ** 2, shininess=rng.uniform(0, 1))
            material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
        tile = np.clip(np.sort(knobs[:3])[1] + 2 * knobs[4], 0.05, 3) * log_uniform(rng, 0.5, 3) if wild else log_uniform(rng, 1.5, 3) if i < walls else log_uniform(rng, 0.4, 1.2)
        if is_far(knobs) and paint == name and i > 0:
            tile = log_uniform(rng, *(FACADE_TILES if kind == "facade" else WINDOW_TILES if kind == "windows" else FAR_TILES if building else (0.4, 1.2)))
            tile = 2 * knobs[2] / np.ceil(2 * knobs[2] / tile) if kind == "windows" else tile
        tile = 1 if isinstance(scan, str) else tiles.setdefault(paint, tile) if COMPOUND else tile
        if MOVES and i == 0:
            span, aside = max(knobs[:2] + 2 * knobs[4]), copy.deepcopy(rng)
            pictures = [wild_paint(aside, looks) if wild else calm_paint(aside, looks, kind) for _ in range(2)]
            texture(spec, "whole_floor", never_repeating(aside, pictures, span, tile), mj.mjtTexture.mjTEXTURE_2D)
            material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "whole_floor"
            uvs, tile = uvs / span + 0.5, 1
        if with_band[i]:
            along = points[:, rng.integers(3)]
            uvs, tile = np.repeat((0.01 + 0.98 * (along - along.min()) / np.ptp(along))[:, None], 2, 1), 1
        spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.ravel(), usertexcoord=(uvs / tile).ravel(), userfacetexcoord=faces.ravel(),
                      usernormal=normals.ravel(), userfacenormal=faces.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, material=paint, contype=0, conaffinity=0, castshadow=i > 0 or not COMPOUND,
                                pos=shift, quat=np.roll(Rotation.from_matrix(turn).as_quat(), 1))
    for i in range(FRAMES):
        spec.worldbody.add_camera(name=f"camera{i}")
    return spec.compile()


class NoWalk(Exception):
    pass


# a person's walk from where the first photo stood, around the pile or past it, looking at it all the while
def walk_around(rng, start, middle):
    away, share = start - middle, np.linspace(0, 1, WALK)
    reach, lift = np.linalg.norm(away), np.arcsin(away[2] / np.linalg.norm(away))
    reaches = reach * rng.uniform(*NEARER) ** min_jerk(share)
    lifts = lift + (np.radians(rng.uniform(*ENDS_AT)) - lift) * min_jerk(share)
    angles = np.arctan2(away[1], away[0]) + rng.choice([-1, 1]) * np.radians(rng.uniform(*AROUND)) * share
    ways = np.stack([np.cos(lifts) * np.cos(angles), np.cos(lifts) * np.sin(angles), np.sin(lifts)], 1)
    return middle + reaches[:, None] * ways


def turned_around(eye, thing):
    ways = (eye - thing) / np.linalg.norm(eye - thing, axis=1)[:, None]
    return np.degrees(np.arccos((ways @ ways[0]).clip(-1, 1))).max()


def walk(rng, start, turn, middle):
    share, away = np.linspace(0, 1, WALK), start - middle
    if rng.random() < OF_THE_WALKS_AROUND:
        angles = np.arctan2(away[1], away[0]) + rng.choice([-1, 1]) * np.radians(rng.uniform(*AROUND)) * share
        reach = np.linalg.norm(away[:2]) * (1 + (rng.uniform(*NEARER) - 1) * share)
        flat = middle[:2] + reach[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)
    else:
        ahead = -away[:2] / np.linalg.norm(away[:2])
        beside = middle[:2] + rng.choice([-1, 1]) * rng.uniform(*PASSED_BY) * np.linalg.norm(away[:2]) * np.array([-ahead[1], ahead[0]])
        flat = start[:2] + rng.uniform(*WALKED) * share[:, None] * (beside - start[:2])
    eye = np.column_stack([flat, np.full(WALK, start[2])])
    return along(rng, eye, turn, middle)


def along(rng, eye, turn, middle):
    share, start = np.linspace(0, 1, WALK), eye[0]
    seconds = min(np.linalg.norm(np.diff(eye[:, :2], axis=0), axis=1).sum() / rng.uniform(*STRIDE), LONGEST)
    shake, move, _ = real_shake(rng, seconds * share)
    framed = Rotation.from_matrix(turn @ looking(start, middle).T).as_rotvec()
    glance = np.radians(rng.normal(0, GLANCES)) * np.sin(share * rng.uniform(1, 3) * np.pi)
    turns = np.stack([Rotation.from_rotvec(framed * (1 - part)).as_matrix() @ looking(at, middle) @ Rotation.from_euler("z", aside).as_matrix() for at, part, aside in zip(eye, min_jerk((3 * share).clip(0, 1)), glance)])
    shaken = Rotation.from_rotvec(shake - shake[0]).as_matrix()
    return eye + np.einsum("nji,nj->ni", turns, move - move[0]), np.einsum("nji,njk->nik", shaken, turns)


def walked(rng, renderer, model, data, own, middles, walls, knobs, points, first, turn, fov):
    middle, good = (points.min(0) + points.max(0)) / 2, []
    if SCANS:
        aimed(model, data, first[None], turn[None], fov)
        seen_at(renderer, model, data, own, middles, 0)
        main = middles[0, walls + np.bincount(labelled(renderer).ravel(), minlength=model.ngeom + 1)[walls + 1:].argmax()]
    for _ in range(WALKS):
        if SCANS:
            looked_at = [main, middle][rng.integers(2)]
            eye = walk_around(rng, first, looked_at)
            if turned_around(eye, main) < LEAST_TURNED:
                continue
            eye, turns = along(rng, eye, turn, looked_at)
        else:
            eye, turns = walk(rng, first, turn, middle)
        if gaps(eye[:, None], knobs, own[:WALK], middles[:WALK]) < CLEAR:
            continue
        aimed(model, data, eye, turns, fov)
        seen, cut = [], []
        for i in range(WALK):
            seen_at(renderer, model, data, own, middles, i)
            labels = labelled(renderer)
            count = lambda pixels: np.bincount(pixels.ravel(), minlength=model.ngeom + 1)[walls + 1:]
            seen.append(count(labels))
            cut.append(count(np.concatenate([labels[[0, -1]], labels[:, [0, -1]].T])))
        seen, cut = np.stack(seen), np.stack(cut)
        clear, covered = seen > CLEAR_PIXELS, seen.sum(1) / LABELS ** 2
        if SCANS and clear.sum(0).min() < CLEAR_IN:
            continue
        if (covered >= IN_COMMON * covered[0]).all() and seen.max() < MOST_NEAR * LABELS ** 2 and ((clear[1:] & clear[:-1]).sum(1) >= IN_COMMON * clear[:-1].sum(1)).all() and clear.any(1).all():
            good.append(((clear & (cut == 0)).any(0).sum(), eye, turns))
            if good[-1][0] == clear.shape[1] or len(good) == GOOD_WALKS:
                break
    if not good:
        raise NoWalk
    return max(good, key=lambda one: one[0])[1:]


def aimed(model, data, eye, turns, fov):
    model.cam_pos[:len(eye)], model.cam_fovy[:] = eye, fov
    model.cam_quat[:len(eye)] = np.roll(Rotation.from_matrix((turns * np.array([1, -1, -1])[:, None]).transpose(0, 2, 1)).as_quat(), 1, axis=1)
    mj.mj_forward(model, data)


def seen_at(renderer, model, data, turns, shifts, i):
    own = np.empty((model.nmesh, 9))
    for matrix, quat in zip(own, model.mesh_quat):
        mj.mju_quat2Mat(matrix, quat)
    data.geom_xpos[:] = shifts[i] + np.einsum("nij,nj->ni", turns[i], model.mesh_pos)
    data.geom_xmat[:] = (turns[i] @ own.reshape(-1, 3, 3)).reshape(-1, 9)
    renderer.update_scene(data, camera=i)


def labelled(renderer):
    renderer.enable_segmentation_rendering()
    labels = (renderer.render()[..., 0] + 1).astype(np.uint8)
    renderer.disable_segmentation_rendering()
    return labels


def outlines(points, eye, look, fov):
    x, y, z = (look @ (points - eye).T).reshape(3, -1, TOUCH)
    flat = np.stack([x, y], -1) / z[..., None] / np.tan(np.radians(fov) / 2) * LABELS / 2
    return np.array([ConvexHull(one).volume for one in flat])


def worth_seeing(renderer, model, data, turns, shifts, walls, targets, clear):
    for i in CHECKED:
        seen_at(renderer, model, data, turns, shifts, i)
        labels = labelled(renderer)
        if EASY and not COMPOUND and max(labels[[0, -1]].max(), labels[:, [0, -1]].max()) > walls:
            return False
        pixels = np.bincount(labels.ravel(), minlength=len(shifts[i]) + 1)[walls + 1:]
        if FAR:
            pixels, big = np.split(pixels, [len(clear)])
            if (big > CLEAR_PIXELS).sum() < FEWEST_BIG or big.sum() < BIG_COVERED * LABELS ** 2:
                return False
        if (pixels > clear).sum() < (len(pixels) if EASY else LEAST_IN_VIEW) or pixels.sum() < LEAST_COVERED * LABELS ** 2 or pixels[targets - walls].sum() < LEAST_MOVING * LABELS ** 2 or pixels.max() > MOST_OF_VIEW * LABELS ** 2:
            return False
    return True


def action_seen(renderer, model, data, turns, shifts, walls, targets, clear):
    pixels = []
    for i in CHECKED:
        seen_at(renderer, model, data, turns, shifts, i)
        pixels.append(np.bincount(labelled(renderer).ravel(), minlength=len(shifts[i]) + 1)[walls + 1:])
    pixels = np.stack(pixels)
    shown = pixels > clear
    return shown.any(0).all() and (shown.mean(1) >= STILL_CLEAR).all() and pixels.max() <= MOST_OF_VIEW * LABELS ** 2 and (pixels.sum(1) >= LEAST_COVERED * LABELS ** 2).all() and pixels[:, targets - walls].sum(1).mean() >= LEAST_MOVING * LABELS ** 2


def with_a_band(model):
    pictured_by = model.mat_texid[model.geom_matid, mj.mjtTextureRole.mjTEXROLE_RGB]
    return model.tex_height[pictured_by] > model.tex_width[pictured_by]


def drawn(rng, renderer, smooth, model, data, turns, shifts):
    pictures, depths, labels = [], [], []
    for i in range(DRAWN):
        seen_at(renderer, model, data, turns, shifts, i)
        smooth.update_scene(data, camera=i)
        pictures.append(cv2.resize(smooth.render(), (LABELS, LABELS), interpolation=cv2.INTER_AREA))
        renderer.enable_depth_rendering()
        depths.append(renderer.render())
        renderer.disable_depth_rendering()
        labels.append(labelled(renderer))
    pictures, labels = np.stack(pictures), np.stack(labels)
    lit = pictures[:1][labels[:1] > 0] if COMPOUND else pictures
    exposure = min(rng.uniform(*BRIGHTNESS) / lit.mean(), 250 / np.percentile(lit, 99), 3)
    pictures = (pictures * exposure).clip(0, 255).astype(np.uint8)
    return pictures, np.stack(depths).astype(np.float32), labels


def filmed(rng, shapes, group, turns, shifts, points, looks, share_seen):
    fov, walls, renderer = rng.uniform(*FOV), (group == 0).sum(), None
    moving = np.linalg.norm(shifts[-1] - shifts[0], axis=1) > MOVED
    targets = np.flatnonzero(moving if moving.any() else group > 0)
    targets = targets[targets < walls + points.shape[1] // TOUCH]
    alone = [solid(points @ turn.T + shift, faces) for _, _, turn, shift, (points, _, _, faces) in shapes[walls:]] if SCANS else []
    for path in itertools.islice(views(rng, np.array([s[1] for s in shapes]), turns, shifts, targets, points, fov, share_seen), VIEWS):
        if renderer is None:
            paint = copy.deepcopy(rng)
            model = built(rng, shapes, group, looks)
            data = mj.MjData(model)
            renderer = label_renderer(model)
        aimed(model, data, *path, fov)
        clear = np.maximum(CLEAR_PIXELS, SHOWN * (true_outlines(alone, path[0][0], path[1][0], LABELS / 2 / np.tan(np.radians(fov) / 2), LABELS) if SCANS else outlines(points[0], path[0][0], path[1][0], fov))) if COMPOUND else CLEAR_PIXELS
        if MOVES:
            clear = [np.maximum(CLEAR_PIXELS, SHOWN * outlines(points[i], path[0][i], path[1][i], fov)) for i in CHECKED]
        if (action_seen if MOVES else worth_seeing)(renderer, model, data, turns, shifts, walls, targets, clear):
            if WALK:
                path = walked(copy.deepcopy(rng), renderer, model, data, turns, shifts, walls, np.array([s[1] for s in shapes]), points[0], path[0][0], path[1][0], fov)
            renderer.close()
            return *path, fov, paint
    if renderer:
        renderer.close()
    return None


class KeptContext(gl_context.GLContext):
    def free(self):
        pass


gl_context.GLContext = functools.cache(KeptContext)


def renderer_of(model, side, smoothing):
    model.vis.quality.offsamples = smoothing
    return mj.Renderer(model, side, side, max_geom=2 * model.ngeom + 10)


def label_renderer(model):
    sizes = model.tex_height.copy(), model.tex_width.copy()
    flat = model.tex_type == mj.mjtTexture.mjTEXTURE_2D
    model.tex_height[flat] = model.tex_width[flat] = 1
    renderer = renderer_of(model, LABELS, 0)
    model.tex_height[:], model.tex_width[:] = sizes
    return renderer


def planned(seed, looks):
    rng = np.random.default_rng(seed)
    moves = seed in MOVING or seed in MOVING_HELD_OUT
    found, size = None, log_uniform(rng, *SIZES) if moves else 1
    share_seen = rng.uniform(*IN_PICTURE) if VARIED else None
    while found is None:
        share_seen = rng.uniform(*IN_PICTURE) if VARIED and not EXACTLY else share_seen
        shapes, group, points = scans_pile(rng, seed) if SCANS else with_a_street(rng, *compound_pile(rng)) if FAR else compound_pile(rng) if COMPOUND else easy_pile(rng, seed) if EASY else pile(rng, 0 if moves else SINK)
        _, _, own, middles, _ = zip(*shapes)
        own, middles, walls = np.array(own), np.array(middles), (group == 0).sum()
        near = slice(walls, walls + len(points) // TOUCH)
        of_shape = np.einsum("nji,npj->npi", own[near], points.reshape(-1, TOUCH, 3) - middles[near, None])
        group = touching_groups(shapes, group) if moves and not COMPOUND else group
        try:
            own, middles, size = played(rng, shapes, group, size) if moves else (*(np.repeat(x[None], FRAMES, 0) for x in (own, middles)), 1)
        except Unstable as broken:
            print(name_of(seed), broken, "piled again", flush=True)
            continue
        points = np.einsum("fnij,npj->fnpi", own[:, near], of_shape) + middles[:, near, None]
        for _ in range(FILMINGS if moves else 1):
            found = found or filmed(rng, shapes, group, own, middles, points.reshape(FRAMES, -1, 3), looks, share_seen)
    return dict(shapes=shapes, group=group, own=own, middles=middles, size=size, film=found, rng=rng)


def pictured(plan, looks):
    shapes, group, own, middles, size, (eye, turns, fov, paint), rng = plan.values()
    kinds, knobs, *_ = zip(*shapes)
    own, middles = own[:len(eye)], middles[:len(eye)]
    model = built(paint, shapes, group, looks)
    data = mj.MjData(model)
    aimed(model, data, eye, turns, fov)
    renderer = label_renderer(model)
    smooth = renderer_of(model, FINER * LABELS, SMOOTHING)
    pictures, depths, labels = drawn(rng, renderer, smooth, model, data, own, middles)
    renderer.close()
    smooth.close()
    lens = LABELS / 2 / np.tan(np.radians(fov) / 2)
    surface = skins([((points @ turn.T + shift - eye[0]) @ turns[0].T, faces) for _, _, turn, shift, (points, _, _, faces) in shapes[1:]], lens, LABELS) if SCANS else {}
    camera = np.tile(np.eye(4), (len(eye), 1, 1))
    camera[:, :3, :3] = turns @ turns[0].T
    camera[:, :3, 3] = np.einsum("nij,nj->ni", turns, eye[0] - eye) * size
    seen = np.stack([np.bincount(l.ravel(), minlength=len(shapes) + 1)[1:] for l in labels])
    truth = dict(kinds=np.array([-1 if isinstance(kind, str) else kind for kind in kinds]), knobs=np.array(knobs) * [size, size, size, 1, size, 1, 1, 1], turns=(turns[0] @ own).swapaxes(0, 1), shifts=((middles - eye[0]) @ turns[0].T * size).swapaxes(0, 1), group=group, seen=seen, **(dict(touching([(kind, knobs, *at, points) for (kind, knobs, _, _, points), *at in zip(shapes, own[0], middles[0])], group), look=model.geom_matid.copy(), banded=with_a_band(model)) if COMPOUND and not SCANS else {}), **(placed_as(kinds[1:], turns[0] @ own[0, 1:], (middles[0, 1:] - eye[0]) @ turns[0].T, np.array(knobs)[1:, :3].max(1)) if SCANS else {}))
    lenses = np.tile(np.array([[lens, 0, LABELS / 2], [0, lens, LABELS / 2], [0, 0, 1]]), (len(eye), 1, 1))
    return dict(pictures=pictures, depths=depths * np.float32(size), labels=labels, truth=truth, surface=surface, camera=dict(intrinsics=lenses, extrinsics=camera, hw=np.array([LABELS, LABELS])))


def assert_same_scene(name, truth, labels):
    photo = np.load(CACHE / ("scanned_floor_1000" if SCANS else "blocks_compound") / f"{name}.scene.npz")
    same = {k: np.array_equal(truth[k], photo[k]) for k in ("kinds", "knobs", "group")} | {k: np.allclose(truth[k][:, 0], photo[k][:, 0], atol=1e-5) for k in ("turns", "shifts")} | {"labels": np.array_equal(labels[0], photo["labels"][0])}
    assert all(same.values()), (name, same)


def save(name, made):
    step = LABELS // PATCHES
    at_patches = {k: made[k][:, step // 2::step, step // 2::step] for k in ("depths", "labels")}
    if WALK:
        assert_same_scene(name, made["truth"], at_patches["labels"])
    if WALK or MOVES or SCANS:
        written(OUT / f"{name}.pixels.npz", lambda f: np.savez_compressed(f, labels=made["labels"], depths=made["depths"].astype(np.float32 if SCANS else np.float16)))
    if SCANS:
        written(OUT / f"{name}.surface.npz", lambda f: np.savez(f, **made["surface"]))
    strip = made["pictures"].reshape(-1, LABELS, 3)[..., ::-1]
    (OUT / f"{name}.png").write_bytes(cv2.imencode(".png", strip)[1].tobytes())
    written(OUT / f"{name}.scene.npz", lambda f: np.savez(f, **made["truth"], **made["camera"], **at_patches))


def equirectangular(path):
    light = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., 2::-1].astype(np.float32)
    light = cv2.resize(light, (2 * SKY, SKY), interpolation=cv2.INTER_AREA).clip(0)
    light *= 0.4 / np.median(light)
    return ((light / (1 + light)) ** (1 / 2.2) * 255).astype(np.uint8)


def crops_of(job):
    seed, path = job
    rng, crops = np.random.default_rng(seed), []
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]
    for _ in range(40):
        side = int(rng.uniform(0.12, 0.4) * min(image.shape[:2]))
        y, x = (rng.integers(n - side) for n in image.shape[:2])
        crop = cv2.resize(image[y:y + side, x:x + side], (CROP, CROP), interpolation=cv2.INTER_AREA)
        same = lambda colour, off: (np.abs(crop.astype(int) - colour).max(-1) < off).mean()
        if same(0, 8) < 0.003 and same(255, 8) < 0.1 and same(crop[0, 0], 4) < 0.1 and crop.std((0, 1)).max() > FLATTEST:
            crops.append(crop)
        if len(crops) == CROPS_EACH:
            break
    return crops


def pictures_in(folder):
    return [cv2.resize(cv2.imread(str(p), cv2.IMREAD_COLOR), (2 * CROP, 2 * CROP), interpolation=cv2.INTER_AREA)[..., ::-1] for p in sorted(folder.iterdir())]


def save_looks():
    looks = dict(skies=[equirectangular(p) for p in sorted(SKIES.glob("*.hdr"))], noise=[noise_field(np.random.default_rng(i)) for i in range(NOISES)])
    for kind in sorted(MATERIALS.iterdir()):
        looks[kind.name] = pictures_in(kind)
    with ThreadPoolExecutor(12) as pool:
        looks["label"] = [c for found in pool.map(crops_of, enumerate(sorted(DATA.glob("gso/*/texture.png")))) for c in found]
    np.savez(LOOKS, **{k: np.stack(v) for k, v in looks.items()})
    print({k: len(v) for k, v in looks.items()})


def plan(seed):
    start, made = time.time(), planned(seed, looks)
    written(plan_of(seed), lambda f: pickle.dump(made, f))
    return name_of(seed), time.time() - start


def draw(seed):
    start, saved = time.time(), plan_of(seed)
    try:
        made = pictured(pickle.loads(saved.read_bytes()) if saved.exists() else planned(seed, looks), looks)
    except NoWalk:
        print(name_of(seed), "no walk found, not drawn", flush=True)
        return name_of(seed), time.time() - start
    save(name_of(seed), made)
    saved.unlink(missing_ok=True)
    return name_of(seed), time.time() - start


def plan_of(seed):
    return OUT / f"{name_of(seed)}.plan.pkl"


def name_of(seed):
    return f"b{seed:06d}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--only", choices=("plan", "draw", "notes"))
    args = p.parse_args()
    seeds = [*HELD_OUT, *TRAIN] if args.first is None else range(args.first, args.first + args.count)
    OUT.mkdir(parents=True, exist_ok=True)
    if not LOOKS.exists():
        save_looks()
    if args.only != "notes":
        global looks
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        looks, work, made = dict(np.load(LOOKS)), *((plan, ("scene.npz", "plan.pkl")) if args.only == "plan" else (draw, ("scene.npz",)))
        if FAR:
            looks["skies"] = np.stack([equirectangular(path) for path in sorted(SKIES.glob("*.hdr"))])
            looks["facade"] = pictures_in(DATA / "facades")
        elif COMPOUND:
            looks["skies"] = looks["skies"][[path.stem not in BROKEN_SKIES for path in sorted(SKIES.glob("*.hdr"))]]
        start, left = time.time(), [s for s in seeds if not any((OUT / f"{name_of(s)}.{end}").exists() for end in made)]
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            for done, (name, took) in enumerate(pool.imap_unordered(work, left), 1):
                print(name, f"{work.__name__} in {took:.2f}s, {done} of {len(left)} in {time.time() - start:.0f}s", flush=True)
    if args.only in (None, "notes"):
        model, start = Pi4Reader().cuda(), time.time()
        for done, seed in enumerate(seeds, 1):
            saved_tokens(model, OUT, name_of(seed), NOTES, LABELS)
            print(name_of(seed), f"notes, {done} of {len(seeds)} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
