# Training stage 1: still scenes of basic shapes under a walking camera, the true shapes known
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from genpoint3d.inputs.mujoco_clips import looking, min_jerk, real_shake
from genpoint3d.model.shape_slots import FPS, FRAMES, LABELS, Shapes, bent, half_width

KINDS = ("box", "rod", "ball", "cone")
OUT = Path.home() / "scratch/cache/blocks384"
LOOKS = OUT / "looks.npz"
DATA = Path.home() / "data"
SKIES = DATA / "skies"
CROP, CROPS_EACH, FLATTEST, SKY = 256, 2, 14.0, 1024
MOST_SHAPES, GROUPS, IN_GROUP = 250, (12, 36), (1, 8)
SCALES, SCALE_SHARES = ((0.6, 2.0), (0.2, 0.6), (0.08, 0.2)), (0.25, 0.5, 0.25)
THINNEST, CORE = 0.012, 0.004
CORNER, EDGE, TOUCH, DROPS = 12, 10, 32, 6
FOV, CLEAR, TRIES, VIEWS = (31.0, 97.0), 0.25, 60, 40
LEAST_IN_VIEW, CLEAR_PIXELS, LEAST_COVERED, MOST_OF_VIEW = 15, 60, 0.35, 0.4
BRIGHTNESS, SMOOTHING, FINER = (70, 140), 4, 2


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


def outline(knobs):
    wide, deep, high, roundness, dilate, taper, bend, hollow = knobs
    inner, half = min(wide, deep) / 2, high / 2
    top = (taper - 1) * inner
    open_ = hollow > 0 and hollow * max(taper, 1) * inner > dilate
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
        steps = np.linspace(0, 1, 17 if bend and i % 2 else 2)
        crease = -roundness * inner
        if (a[0] - crease) * (b[0] - crease) < 0:
            steps = np.sort(np.append(steps, (crease - a[0]) / (b[0] - a[0])))
        parts.append((a + steps[:, None] * (b - a) + out, np.full(len(steps), facing[i]), i % 2 == 0))
        if dilate and (open_ or i < 2):
            turn = facing[i] + np.linspace(0, 1, EDGE + 1) * ((facing[(i + 1) % 4] - facing[i]) % (2 * np.pi))
            parts.append((b + dilate * np.stack([np.cos(turn), np.sin(turn)], 1), turn, False))
    return parts, inner


def bent_with_normals(points, normals, knobs):
    bend = lambda x: bent(torch.tensor(x), torch.tensor(knobs)).numpy()
    first = np.cross(normals, np.eye(3)[np.abs(normals).argmin(1)])
    second = np.cross(normals, first)
    moved = bend(points)
    normals = np.cross(bend(points + 1e-5 * second) - moved, bend(points + 1e-5 * first) - moved)
    return moved, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def mesh_of(knobs):
    parts, inner = outline(knobs)
    wide, deep, roundness = knobs[0], knobs[1], knobs[3]
    quarter = np.arange(4)[:, None]
    angle = (quarter * np.pi / 2 + np.linspace(0, np.pi / 2, CORNER + 1)).ravel()
    sign = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]).repeat(CORNER + 1, 0)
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
        i, j = (x.ravel() for x in np.meshgrid(np.arange(len(s) - 1), np.arange(n - 1), indexing="ij"))
        a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
        faces.append(np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]) + count)
        count += len(points[-1])
    points, normals, uvs, faces = (np.concatenate(x) for x in (points, normals, uvs, faces))
    if knobs[6]:
        points, normals = bent_with_normals(points, normals, knobs)
        faces = faces[:, ::-1]
    a, b, c = points[faces].transpose(1, 0, 2)
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
    return points, normals, uvs, faces


def placed(points, turn, shift):
    return points @ turn.T + shift


def gap(points, knobs, turns, shifts):
    shapes = Shapes(*(torch.tensor(np.array(x), dtype=torch.float32)[None] for x in (knobs, turns, shifts, np.ones(len(knobs)))))
    return shapes.distance(torch.tensor(points, dtype=torch.float32)[None]).min().item()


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
        copies = rng.integers(2, 7) if rng.random() < 0.2 else 1
        step = turn[:, rng.integers(3)] * scale * rng.uniform(0.1, 0.4)
        for i in range(copies):
            smaller = rng.uniform(0.93, 1) ** i
            resized = knobs * np.array([smaller, smaller, smaller, 1, smaller, 1, 1, 1])
            shapes.append((kind, resized, own, shift + i * step, (mesh[0] * smaller, mesh[1], mesh[2] * smaller, mesh[3])))
    return shapes


def ground_and_walls(rng):
    radius, still = log_uniform(rng, 10, 30), np.eye(3)
    knobs = np.array([2 * radius, 2 * radius, 1, 1, 0, 1, 0, 0])
    shapes = [(KINDS.index("rod"), knobs, still, np.array([0, 0, -0.5]), mesh_of(knobs))]
    turn, high = rng.uniform(0, 90), rng.uniform(2.2, 5)
    for side in rng.permutation(4)[:rng.integers(1, 5) if rng.random() < 0.6 else 0]:
        away, thick = rng.uniform(4, 7), rng.uniform(0.08, 0.3)
        knobs = np.array([thick, 15, high, 0, 0, 1, 0, 0])
        turned_ = Rotation.from_euler("z", turn + side * 90, degrees=True).as_matrix()
        shapes.append((KINDS.index("box"), knobs, turned_, turned_ @ [away + thick / 2, 0, high / 2 - 0.05], mesh_of(knobs)))
    return shapes


def pile(rng):
    shapes = ground_and_walls(rng)
    centres = rng.uniform(-1.2, 1.2, (rng.integers(1, 4), 2))
    group = [0] * len(shapes)
    touching = [np.zeros((0, 3))]
    for g in range(1, rng.integers(*GROUPS) + 1):
        new = one_group(rng)
        if len(shapes) + len(new) > MOST_SHAPES:
            break
        points = np.concatenate([placed(p[rng.integers(len(p), size=TOUCH)], turn, shift) for _, _, turn, shift, (p, *_) in new])
        at = rng.choice(centres) + rng.normal(0, 0.5, 2) if rng.random() < 0.7 else rng.uniform(-3, 3, 2)
        lift = np.array([*at, 6 - points[:, 2].min()])
        _, knobs, turns, shifts, _ = zip(*new)
        _, all_knobs, all_turns, all_shifts, _ = zip(*shapes)
        there = np.concatenate(touching)
        for _ in range(DROPS):
            space = gap(points + lift, all_knobs, all_turns, all_shifts)
            if len(there):
                space = min(space, gap(there - lift, knobs, turns, shifts))
            lift[2] -= space
        lift[2] -= rng.uniform(0, 0.1) * np.ptp(points[:, 2])
        shapes += [(k, a, turn, shift + lift, m) for k, a, turn, shift, m in new]
        group += [g] * len(new)
        touching.append(points + lift)
    return shapes, np.array(group)


def walk(rng, shapes, walls):
    _, knobs, turns, shifts, _ = zip(*shapes)
    share = np.arange(FRAMES) / (FRAMES - 1)
    for _ in range(TRIES):
        height, length = rng.uniform(0.4, 2.2), rng.uniform(0.4, 2.6)
        angle, reach = rng.uniform(0, 2 * np.pi), rng.uniform(1, 3.5)
        target = shifts[rng.integers(walls, len(shapes))] * [1, 1, 0.7]
        if rng.random() < 0.6:
            angles = angle + rng.choice([-1, 1]) * length / reach * share
            eye = np.stack([target[0] + reach * np.cos(angles), target[1] + reach * np.sin(angles), np.full(FRAMES, height)], 1)
            aim = target + share[:, None] * rng.normal(0, 0.4, 3)
        else:
            start = np.array([target[0] + reach * np.cos(angle), target[1] + reach * np.sin(angle), height])
            ahead = (target - start) * [1, 1, 0]
            eye = start + share[:, None] * length * ahead / np.linalg.norm(ahead)
            side = min_jerk(share)[:, None] * np.cross(ahead, [0, 0, 1]) * rng.uniform(-0.4, 0.4)
            aim = target + ahead + side
        turn, move, _ = real_shake(rng, np.arange(FRAMES) / FPS)
        looks = np.stack([looking(e, a) for e, a in zip(eye, aim)])
        eye = eye + np.einsum("nji,nj->ni", looks, move)
        looks = np.einsum("nji,njk->nik", Rotation.from_rotvec(turn).as_matrix(), looks)
        if gap(eye, knobs, turns, shifts) > CLEAR:
            return eye, looks
    return None


def pattern(rng):
    colours = rng.uniform(0, 255, (2, 3))
    kind = rng.integers(4)
    if kind == 0:
        return np.tile(colours[0], (8, 8, 1)).astype(np.uint8)
    noise = sum(cv2.resize(rng.random((n, n), dtype=np.float32), (CROP, CROP), interpolation=cv2.INTER_CUBIC) / n ** 0.5 for n in (3, 6, 12, 24, 48, 96))
    noise = (noise - noise.min()) / np.ptp(noise)
    y, x = np.mgrid[:CROP, :CROP] / CROP
    bands = {1: noise, 2: (np.sin((x + 0.15 * noise) * 2 * np.pi * rng.integers(1, 9)) > 0), 3: ((np.floor(x * 8) + np.floor(y * 8)) % 2)}[kind]
    mix = (0.85 * bands + 0.15 * noise)[..., None]
    return (mix * colours[0] + (1 - mix) * colours[1]).astype(np.uint8)


def painted(rng, crops):
    if rng.random() < 0.35:
        image = pattern(rng)
    else:
        image = (crops[rng.integers(len(crops))] * rng.uniform(0.6, 1.15, 3)).clip(0, 255).astype(np.uint8)
    image = np.concatenate([image, image[:, ::-1]], 1)
    return np.ascontiguousarray(np.concatenate([image, image[::-1]], 0))


def sky_box(rng, sky):
    size = SKY // 2
    b, a = np.meshgrid(*[(np.arange(size) + 0.5) / size * 2 - 1] * 2, indexing="ij")
    one = np.ones_like(a)
    ways = np.stack([np.stack(f, -1) for f in ((one, -b, -a), (-one, -b, a), (a, one, b), (a, -one, -b), (a, -b, one), (-a, -b, -one))])
    ways = ways.reshape(-1, size, 3) / np.linalg.norm(ways.reshape(-1, size, 3), axis=-1, keepdims=True)
    height, width = sky.shape[:2]
    across = ((np.arctan2(ways[..., 0], ways[..., 2]) / (2 * np.pi) + rng.random()) % 1) * width
    down = np.arccos(ways[..., 1].clip(-1, 1)) / np.pi * height
    return cv2.remap(sky, across.astype(np.float32), down.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def texture(spec, name, image, kind):
    made = spec.add_texture(name=name, type=kind, height=image.shape[0], width=image.shape[1], nchannel=3)
    made.data = image.tobytes()


def lights(rng, spec):
    warmth = lambda: 1 + rng.uniform(-0.2, 0.2) * np.array([1, 0, -1])
    bulbs = rng.integers(0, 6)
    ambient = rng.uniform(0.2, 0.55)
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [ambient] * 3, [0] * 3, [0] * 3
    around, up = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(20, 85))
    way = np.array([np.cos(around) * np.cos(up), np.sin(around) * np.cos(up), np.sin(up)])
    sun = rng.uniform(0.3, 0.9)
    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=20 * way, dir=-way, diffuse=sun * warmth(), specular=[0.3] * 3, castshadow=True)
    for _ in range(bulbs):
        at = np.array([*rng.uniform(-4, 4, 2), rng.uniform(1.5, 5)])
        spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_SPOT, pos=at, dir=[0, 0, -1], cutoff=80, exponent=1, attenuation=[1, 0, 0.05],
                                 diffuse=rng.uniform(0.2, 0.9) / bulbs ** 0.5 * warmth(), specular=[0.3] * 3, castshadow=True)


def built(rng, shapes, looks):
    spec = mj.MjSpec()
    spec.visual.global_.offwidth = spec.visual.global_.offheight = FINER * LABELS
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 4096, 0
    spec.visual.map.znear, spec.visual.map.zfar, spec.visual.map.shadowclip = 0.005, 10, 1
    spec.stat.extent, spec.stat.center = 8, [0, 0, 0]
    texture(spec, "sky", sky_box(rng, looks["skies"][rng.integers(len(looks["skies"]))]), mj.mjtTexture.mjTEXTURE_SKYBOX)
    lights(rng, spec)
    for i, (_, knobs, turn, shift, (points, normals, uvs, faces)) in enumerate(shapes):
        name = f"shape{i}"
        texture(spec, name, painted(rng, looks["crops"]), mj.mjtTexture.mjTEXTURE_2D)
        material = spec.add_material(name=name, specular=rng.uniform(0, 0.8), shininess=rng.uniform(0, 1))
        material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
        tile = np.clip(np.sort(knobs[:3])[1] + 2 * knobs[4], 0.05, 3) * log_uniform(rng, 0.5, 3)
        spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.ravel(), usertexcoord=(uvs / tile).ravel(), userfacetexcoord=faces.ravel(),
                      usernormal=normals.ravel(), userfacenormal=faces.ravel(), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0, conaffinity=0,
                                pos=shift, quat=np.roll(Rotation.from_matrix(turn).as_quat(), 1))
    for i in range(FRAMES):
        spec.worldbody.add_camera(name=f"camera{i}")
    return spec.compile()


def aimed(model, data, eye, turns, fov):
    model.cam_pos[:], model.cam_fovy[:] = eye, fov
    model.cam_quat[:] = np.roll(Rotation.from_matrix((turns * np.array([1, -1, -1])[:, None]).transpose(0, 2, 1)).as_quat(), 1, axis=1)
    mj.mj_forward(model, data)


def labelled(renderer):
    renderer.enable_segmentation_rendering()
    labels = (renderer.render()[..., 0] + 1).astype(np.uint8)
    renderer.disable_segmentation_rendering()
    return labels


def worth_seeing(renderer, data, walls):
    for i in (0, FRAMES // 2, FRAMES - 1):
        renderer.update_scene(data, camera=i)
        pixels = np.bincount(labelled(renderer).ravel(), minlength=walls + 2)[walls + 1:]
        if (pixels > CLEAR_PIXELS).sum() < LEAST_IN_VIEW or pixels.sum() < LEAST_COVERED * LABELS ** 2 or pixels.max() > MOST_OF_VIEW * LABELS ** 2:
            return False
    return True


def drawn(rng, renderer, data, smooth):
    pictures, depths, labels = [], [], []
    for i in range(FRAMES):
        renderer.update_scene(data, camera=i)
        smooth.update_scene(data, camera=i)
        pictures.append(cv2.resize(smooth.render(), (LABELS, LABELS), interpolation=cv2.INTER_AREA))
        renderer.enable_depth_rendering()
        depths.append(renderer.render())
        renderer.disable_depth_rendering()
        labels.append(labelled(renderer))
    pictures = np.stack(pictures)
    exposure = min(rng.uniform(*BRIGHTNESS) / pictures.mean(), 255 / np.percentile(pictures, 97), 3)
    pictures = (pictures * exposure).clip(0, 255).astype(np.uint8)
    return pictures, np.stack(depths).astype(np.float32), np.stack(labels)


def filmed(rng, shapes, walls, looks):
    model = built(rng, shapes, looks)
    data = mj.MjData(model)
    renderer_of = lambda side: mj.Renderer(model, side, side, max_geom=2 * model.ngeom + 10)
    with renderer_of(LABELS) as renderer:
        for _ in range(VIEWS):
            path, fov = walk(rng, shapes, walls), rng.uniform(*FOV)
            if path is None:
                return None
            aimed(model, data, *path, fov)
            if worth_seeing(renderer, data, walls):
                model.vis.quality.offsamples = SMOOTHING
                with renderer_of(FINER * LABELS) as smooth:
                    return (*path, fov), drawn(rng, renderer, data, smooth)
    return None


def scene(seed, looks):
    rng = np.random.default_rng(seed)
    found = None
    while found is None:
        shapes, group = pile(rng)
        found = filmed(rng, shapes, (group == 0).sum(), looks)
    (eye, turns, fov), (pictures, depths, labels) = found
    kinds, knobs, own, shifts, _ = zip(*shapes)
    lens = LABELS / 2 / np.tan(np.radians(fov) / 2)
    camera = np.tile(np.eye(4), (FRAMES, 1, 1))
    camera[:, :3, :3] = turns @ turns[0].T
    camera[:, :3, 3] = np.einsum("nij,nj->ni", turns, eye[0] - eye)
    seen = np.stack([np.bincount(l.ravel(), minlength=len(shapes) + 1)[1:] for l in labels])
    truth = dict(kinds=np.array(kinds), knobs=np.array(knobs), turns=turns[0] @ np.array(own), shifts=(np.array(shifts) - eye[0]) @ turns[0].T, group=group, seen=seen)
    lenses = np.tile(np.array([[lens, 0, LABELS / 2], [0, lens, LABELS / 2], [0, 0, 1]]), (FRAMES, 1, 1))
    return dict(pictures=pictures, depths=depths, labels=labels, truth=truth, camera=dict(intrinsics=lenses, extrinsics=camera, hw=np.array([LABELS, LABELS])))


def save(name, made):
    np.save(OUT / f"{name}.npy", made["pictures"])
    np.save(OUT / f"{name}.depth384.npy", made["depths"])
    np.save(OUT / f"{name}.labels384.npy", made["labels"])
    np.savez(OUT / f"{name}.camera.npz", **made["camera"], video=name)
    np.savez(OUT / f"{name}.shapes.npz", **made["truth"])


def equirectangular(path):
    light = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., 2::-1].astype(np.float32)
    light = cv2.resize(light, (2 * SKY, SKY), interpolation=cv2.INTER_AREA).clip(0)
    light *= 0.4 / np.median(light)
    return ((light / (1 + 0.4 * light)).clip(0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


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


def save_looks():
    OUT.mkdir(parents=True, exist_ok=True)
    pictures = sorted(DATA.glob("gso/*/texture.png")) + sorted(DATA.glob("props/*/textures/*_diff_*"))
    with ThreadPoolExecutor(12) as pool:
        crops = [c for found in pool.map(crops_of, enumerate(pictures)) for c in found]
    skies = [equirectangular(p) for p in sorted(SKIES.glob("*.hdr"))]
    np.savez(LOOKS, crops=np.stack(crops), skies=np.stack(skies))
    print(len(crops), "crops", len(skies), "skies")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    args = p.parse_args()
    torch.set_num_threads(1)
    if not LOOKS.exists():
        save_looks()
    looks = dict(np.load(LOOKS))
    for seed in range(args.first, args.first + args.count):
        start = time.time()
        made = scene(seed, looks)
        middle = time.time()
        save(f"b{seed:06d}", made)
        print(f"b{seed:06d}", len(made["truth"]["kinds"]), "shapes", (made["truth"]["seen"].max(0) > 0).sum(), "seen", f"made {middle - start:.2f}s saved {time.time() - middle:.2f}s", flush=True)


if __name__ == "__main__":
    main()
