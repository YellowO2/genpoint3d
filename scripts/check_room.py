import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

import check_true_world as c
from genpoint3d.harness import score as harness_score

SECONDS, SEEDS, CUT_FRACTIONS = 7.0, 5, (0.25, 0.5, 0.75)
OBJECT_CLIPS = {"toss": ("still", "still", "thrown", "thrown", "dropped")}
CLASSES = ("room", "resting", "moving", "person")
QUERIES = dict(room=400, resting=200, moving=200, person=200)
CANDIDATES = dict(room=8000, thing=800, person=3000)
VOXEL, TRUNCATION, DEPTH_SIDE, DEPTH_STEP = 0.015, 0.045, 256, 2
PLANE_TOLERANCE, PLANE_SHARE, PLANE_TRIES, WALLS, FLOOR_BAND = 0.02, 0.05, 300, 4, 0.02
SMALL_CELL, THREADS, SKIN_REACH = 200, 6, 0.03
SKIN_ROWS, SKIN_COLUMNS = ("true", "skin_smplx", "skin_distance"), ("static", "moving_seen", "moving_hidden_given", "moving_future")
PART_NAMES = ("pelvis", "torso", "head and neck", "right upper arm", "right forearm", "left upper arm", "left forearm and hand", "right thigh", "right shin and foot", "left thigh", "left shin and foot", "right hand")
BONE_NAMES = ("pelvis", "left hip", "right hip", "spine 1", "left knee", "right knee", "spine 2", "left ankle", "right ankle", "spine 3", "left foot", "right foot", "neck", "left collar", "right collar", "head", "left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist", "right wrist",
              "jaw", "left eye", "right eye", *[f"{side} finger {n}" for side in ("left", "right") for n in range(15)])
BONE_OF_JOINT = np.arange(len(BONE_NAMES))
BONE_ROWS = ("bones", "bones_skin_smplx", "bones_skin_distance", "bones_skin_smplx_fused_room")
DISTANCE_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 9.0))
COLUMNS = ("static", "moving_seen", "moving_hidden_short", "moving_hidden_long", "hidden_pooled", "seen", "overall")
SHAPE_COLUMNS = ("static", "moving_seen", "moving_hidden_given", "moving_future")
TABLES = (("chain reaches 1 (true data, labels from the mock, person future given)", "true", ("room", "resting", "moving", "all_but_person")),
          ("person, rigid SMPL-X parts: expected loss, future given (upper bound)", "true", ("person",)),
          ("person future unknown: hold still (the honest forecast)", "hold_still", ("moving", "resting", "person", "all_but_person")),
          ("wrong label: carried object fixed, fused into the room", "wrong_label", ("moving", "resting", "room", "all_but_person")),
          ("search in rounds from the true state (fitted values), reported only", "search", ("moving", "resting")))
SHAPE_TABLE = (("true shapes", "true"), ("64^3 grid shapes (objects and person parts), rays at the marching-cubes mesh", "g64"))


def room_scene(kind, seed, home, catalog):
    c.torch.set_num_threads(THREADS)
    cutoffs = [round(x * c.FRAMES) for x in CUT_FRACTIONS]
    if kind in OBJECT_CLIPS:
        models = [(how, model) for how, (_, model) in zip(OBJECT_CLIPS[kind], c.held_models(seed, catalog))]
        scene = c.make_scene_mj(seed, models, home, cutoffs, camera_moves=True)
        scene.update(person_mesh=np.zeros((c.FRAMES, 0, 3)), person_faces=np.zeros((0, 3), int), person_labels=np.zeros(0, int), skeleton=np.zeros((c.FRAMES, 0, 4, 4)), person_fit=None)
        return dict(scene, name=f"{kind}_{seed}", seed=seed, cutoffs=cutoffs)
    scene = c.make_scene_mj(seed, c.held_models(seed, catalog), home, cutoffs, held=True, camera_moves=True, person="smplx", long_clip=kind)
    return dict(scene, name=f"{kind}_{seed}", seed=seed, cutoffs=cutoffs)


SHELL, MESH = mj.mjtMeshInertia.mjMESH_INERTIA_SHELL, mj.mjtGeom.mjGEOM_MESH


def add_mesh(spec, parent, name, vertices, faces):
    spec.add_mesh(name=name, uservert=np.asarray(vertices, dtype=np.float64).ravel(), userface=np.asarray(faces, dtype=np.int32).ravel(), inertia=SHELL)
    parent.add_geom(type=MESH, meshname=name, contype=0, conaffinity=0)


def static_model(meshes, things):
    spec = mj.MjSpec()
    for b, (vertices, faces) in enumerate(meshes):
        add_mesh(spec, spec.worldbody, f"still{b}", vertices, faces)
    for i, (vertices, faces) in things.items():
        add_mesh(spec, spec.worldbody.add_body(name=f"thing{i}", mocap=True), f"thing{i}", vertices, faces)
    m = spec.compile()
    thing_of = np.full(m.nbody, -1)
    for i in things:
        thing_of[m.body(f"thing{i}").id] = i
    return m, mj.MjData(m), {m.body(f"thing{i}").mocapid[0]: i for i in things}, thing_of


def person_model(parts):
    spec = mj.MjSpec()
    for j, (vertices, faces) in parts.items():
        add_mesh(spec, spec.worldbody, f"part{j}", vertices, faces)
    m = spec.compile()
    return m, mj.MjData(m), np.array(list(parts))


def skinned(scene, record, f):
    return {j: (scene["person_mesh"][f], record["faces"][record["owner"] == j]) for j in np.unique(record["owner"])}


def rigid_parts(scene, record, frames):
    first = frames[0]
    out = {}
    for j in np.unique(record["owner"]):
        faces = record["faces"][record["owner"] == j]
        used, inverse = np.unique(faces, return_inverse=True)
        out[int(j)] = ((scene["person_mesh"][0, used] - first[j, :3, 3]) @ first[j, :3, :3], inverse.reshape(-1, 3))
    return out


def posed(parts, frames):
    return {j: (v @ frames[j, :3, :3].T + frames[j, :3, 3], f) for j, (v, f) in parts.items()}


def closed(vertices, faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    inside = {tuple(e) for e in edges}
    after = {a: b for a, b in edges if (b, a) not in inside}
    vertices, caps = list(vertices), []
    while after:
        start, loop = next(iter(after)), []
        a = start
        while a in after:
            loop.append(a)
            a = after.pop(a)
        centre = len(vertices)
        vertices.append(np.mean([vertices[i] for i in loop], 0))
        caps += [[loop[(n + 1) % len(loop)], loop[n], centre] for n in range(len(loop))]
    return np.array(vertices), np.concatenate([faces, np.array(caps, dtype=faces.dtype).reshape(-1, 3)])


def grid_shape(vertices, faces):
    fraction, low, side = c.shape_grid(vertices, faces, 64)
    return c.grid_mesh(fraction, low, side)


def cast(models, poses, eye, points):
    (m, d, mocap, thing_of), (pm, pd, parts) = models
    for slot, i in mocap.items():
        d.mocap_pos[slot] = poses[i][:3, 3]
        d.mocap_quat[slot] = np.roll(c.quaternion(poses[i][:3, :3]), 1)
    mj.mj_kinematics(m, d)
    mj.mj_kinematics(pm, pd)
    ray = points - eye
    reach = np.linalg.norm(ray, axis=1)
    ray = ray / reach[:, None]
    best, kind, index = np.full(len(points), np.inf), np.full(len(points), -1), np.full(len(points), -1)
    for model, data in ((m, d), (pm, pd)):
        geom, dist = np.zeros(len(points), dtype=np.int32), np.zeros(len(points))
        mj.mj_multiRay(model, data, eye, ray.ravel(), None, 1, -1, geom, dist, None, len(points), 100.0)
        hit = (geom >= 0) & (dist < best)
        best[hit] = dist[hit]
        if model is m:
            body = m.geom_bodyid[geom[hit]]
            kind[hit] = np.where(body == 0, 0, 2)
            index[hit] = np.where(body == 0, geom[hit], thing_of[body])
        else:
            kind[hit], index[hit] = 1, parts[geom[hit]]
    return best, kind, index, ray, reach


def in_view(points, eye, rot):
    cam = c.to_cam(points, eye, rot)
    uv = c.pixels(cam)
    return (cam[:, 2] > c.NEAR) & (uv >= 0).all(1) & (uv < c.SIZE).all(1)


def sample_triangles(triangles, count, rng):
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    pick = rng.choice(len(triangles), count, p=area / area.sum())
    a, b = rng.random((2, count, 1))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = triangles[pick]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0]), pick


def bone_labels():
    return BONE_OF_JOINT[c.smplx_body()["weights"].argmax(1)]


def truth(scene, room, home, rng, bones=False):
    frames = c.FRAMES
    room_meshes = [(room[f"v{b}"], room[f"f{b}"]) for b in range(len(room["names"]))]
    visual = {i: c.mesh_file(c.fetch(t["name"], home) / "visual_geometry.obj") for i, t in enumerate(scene["things"])}
    faces = scene["person_faces"]
    labels = bone_labels() if bones and len(faces) else scene["person_labels"]
    owner = labels[faces[:, 0]]
    still = static_model(room_meshes, visual)
    moving = set(c.clip_moving_bodies(scene))
    triangles = np.concatenate([v[f] for v, f in room_meshes])
    body_of = np.concatenate([np.full(len(f), b) for b, (_, f) in enumerate(room_meshes)])
    room_points, pick = sample_triangles(triangles, CANDIDATES["room"], rng)
    tracks, cls, body = [np.repeat(room_points[None], frames, 0)], [np.full(len(room_points), "room")], [body_of[pick]]
    for i, (v, f) in visual.items():
        local, _ = sample_triangles(v[f], CANDIDATES["thing"], rng)
        tracks.append(local @ scene["poses"][:, i, :3, :3].transpose(0, 2, 1) + scene["poses"][:, i, None, :3, 3])
        cls.append(np.full(len(local), "moving" if i in moving else "resting"))
        body.append(np.full(len(local), i))
    if len(faces):
        if bones:
            mesh = scene["person_mesh"].astype(np.float64)
            _, pick = sample_triangles(mesh[0][faces], CANDIDATES["person"], rng)
            corner = rng.dirichlet(np.ones(3), CANDIDATES["person"])
            tracks.append(np.einsum("nk,fnkd->fnd", corner, mesh[:, faces[pick]]))
            body.append(owner[pick])
        else:
            ids = rng.choice(np.unique(faces), CANDIDATES["person"], replace=False)
            tracks.append(scene["person_mesh"][:, ids].astype(np.float64))
            body.append(labels[ids])
        cls.append(np.full(CANDIDATES["person"], "person"))
    tracks, cls, body = np.concatenate(tracks, 1), np.concatenate(cls), np.concatenate(body)
    seen = np.zeros((frames, tracks.shape[1]), dtype=bool)
    depth = []
    side = DEPTH_SIDE
    grid = (np.arange(side) + 0.5) * c.SIZE / side
    pixel = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    rays = np.column_stack([(pixel - c.SIZE / 2) / c.FOCAL, np.ones(len(pixel))])
    last = max(scene["cutoffs"])
    record = dict(faces=faces, owner=owner)
    for f in range(frames):
        models = (still, person_model(skinned(scene, record, f)))
        eye, rot = scene["eye"][f], scene["rot"][f]
        view = in_view(tracks[f], eye, rot)
        best, _, _, _, reach = cast(models, scene["poses"][f], eye, tracks[f, view])
        seen[f, view] = best >= reach - c.SEEN_TOLERANCE
        if f <= last and f % DEPTH_STEP == 0:
            far = eye + 20.0 * (rays @ rot) / np.linalg.norm(rays, axis=1, keepdims=True)
            dist, kind, index, ray, _ = cast(models, scene["poses"][f], eye, far)
            depth.append(dict(frame=f, dist=dist.astype(np.float32), kind=kind.astype(np.int8), index=index.astype(np.int16), ray=ray.astype(np.float32), eye=eye, rot=rot))
    return dict(tracks=tracks, cls=cls, body=body, seen=seen, depth=depth, visual=visual, room_meshes=room_meshes, faces=faces, owner=owner, labels=labels, moving=moving)


def planes(points, rng):
    heights = points[:, 2]
    tries = rng.choice(heights[heights < np.percentile(heights, 20)], PLANE_TRIES)
    floor = max(tries, key=lambda h: (np.abs(heights - h) < PLANE_TOLERANCE).sum())
    floor = float(np.median(heights[np.abs(heights - floor) < PLANE_TOLERANCE]))
    low, high = points[:, :2].min(0), points[:, :2].max(0)
    quads = [np.array([[low[0], low[1], floor], [high[0], low[1], floor], [high[0], high[1], floor], [low[0], high[1], floor]])]
    left = points[np.abs(heights - floor) > PLANE_TOLERANCE]
    top = float(points[:, 2].max())
    for _ in range(WALLS):
        if len(left) < PLANE_SHARE * len(points):
            break
        best = None
        for _ in range(PLANE_TRIES):
            a, b = left[rng.choice(len(left), 2, replace=False)]
            along = (b - a)[:2]
            if np.linalg.norm(along) < 0.3:
                continue
            normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
            near = np.abs((left[:, :2] - a[:2]) @ normal) < PLANE_TOLERANCE
            if best is None or near.sum() > best[0].sum():
                best = (near, normal, a)
        near, normal, a = best
        if near.sum() < PLANE_SHARE * len(points) or np.ptp(left[near, 2]) < 1.0:
            break
        direction = np.array([normal[1], -normal[0]])
        span = (left[near, :2] - a[:2]) @ direction
        foot = a[:2] + ((left[near, :2] - a[:2]) @ normal).mean() * normal
        ends = [foot + span.min() * direction, foot + span.max() * direction]
        quads.append(np.array([[*ends[0], floor], [*ends[1], floor], [*ends[1], top], [*ends[0], top]]))
        left = left[~near]
    return floor, quads


def environment(record, k, fixed_things, rng):
    used = [x for x in record["depth"] if x["frame"] <= k]
    usable = lambda x: ((x["kind"] == 0) | ((x["kind"] == 2) & np.isin(x["index"], list(fixed_things)))) & np.isfinite(x["dist"])
    cloud = np.concatenate([x["eye"] + x["dist"][usable(x), None] * x["ray"][usable(x)] for x in used])
    low = cloud.min(0) - 2 * TRUNCATION
    shape = np.ceil((cloud.max(0) + 2 * TRUNCATION - low) / VOXEL).astype(int)
    near = np.zeros(shape, dtype=bool)
    near[tuple(np.floor((cloud - low) / VOXEL).astype(int).T)] = True
    near = binary_dilation(near, np.ones((3, 3, 3), dtype=bool), iterations=int(np.ceil(TRUNCATION / VOXEL)))
    cells = np.flatnonzero(near)
    centres = low + (np.column_stack(np.unravel_index(cells, shape)) + 0.5) * VOXEL
    tsdf, weight = np.ones(len(cells), np.float32), np.zeros(len(cells), np.float32)
    for x in used:
        cam = c.to_cam(centres, x["eye"], x["rot"])
        uv = np.floor(c.pixels(cam) * DEPTH_SIDE / c.SIZE).astype(int)
        front = np.flatnonzero((cam[:, 2] > c.NEAR) & (uv >= 0).all(1) & (uv < DEPTH_SIDE).all(1))
        at = uv[front, 1] * DEPTH_SIDE + uv[front, 0]
        good = usable(x)[at]
        idx, at = front[good], at[good]
        sdf = x["dist"][at] - np.linalg.norm(centres[idx] - x["eye"], axis=1)
        keep = sdf > -TRUNCATION
        idx, value = idx[keep], np.clip(sdf[keep] / TRUNCATION, -1, 1)
        tsdf[idx] = (tsdf[idx] * weight[idx] + value) / (weight[idx] + 1)
        weight[idx] += 1
    volume, observed = np.ones(shape, np.float32), np.zeros(shape, dtype=bool)
    volume.flat[cells], observed.flat[cells] = tsdf, weight > 0
    vertices, faces, _, _ = marching_cubes(volume, 0.0, spacing=(VOXEL,) * 3, mask=observed)
    vertices = vertices + low + VOXEL / 2
    floor, quads = planes(cloud, rng)
    cap = lambda n: [[4 * n, 4 * n + 1, 4 * n + 2], [4 * n, 4 * n + 2, 4 * n + 3], [4 * n, 4 * n + 2, 4 * n + 1], [4 * n, 4 * n + 3, 4 * n + 2]]
    faces = faces[(np.abs(vertices[faces, 2] - floor) > FLOOR_BAND).any(1)]
    vertices, faces = np.concatenate([vertices, quads[0]]), np.concatenate([faces, np.array(cap(0)) + len(vertices)])
    walls = (np.concatenate(quads[1:]), np.array([cap(n) for n in range(len(quads) - 1)]).reshape(-1, 3)) if len(quads) > 1 else (quads[0], np.array(cap(0)))
    return vertices, faces, floor, len(quads), walls


def rigid_person(parts, frames):
    def carry(part, point, q):
        local = frames[q, part, :3, :3].T @ (point - frames[q, part, :3, 3])
        return frames[:, part, :3, :3] @ local + frames[:, part, :3, 3]
    return dict(mesh=lambda q: posed(parts, frames[q]), carry=carry)


def on_triangle(triangles, point):
    a, b, c_ = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normal = np.cross(b - a, c_ - a)
    area = (normal ** 2).sum(1)
    height = ((point - a) * normal).sum(1) / area
    flat = point - normal * height[:, None]
    u = (np.cross(c_ - b, flat - b) * normal).sum(1) / area
    v = (np.cross(a - c_, flat - c_) * normal).sum(1) / area
    corner = np.column_stack([u, v, 1 - u - v])
    miss = np.abs(height) * np.sqrt(area) + np.abs(corner.clip(None, 0)).sum(1) * np.sqrt(np.sqrt(area))
    best = np.argmin(miss)
    return best, corner[best]


def skin_person(record, weights, frames, rest, bind):
    relative = frames @ np.linalg.inv(bind)

    def vertices(f):
        moved = np.einsum("jab,vb->jva", relative[f, :, :3, :3], rest) + relative[f, :, None, :3, 3]
        return np.einsum("vj,jva->va", weights, moved)

    def tracks(ids):
        moved = np.einsum("fjab,vb->fjva", relative[:, :, :3, :3], rest[ids]) + relative[:, :, None, :3, 3]
        return np.einsum("vj,fjva->fva", weights[ids], moved)

    def carry(part, point, q):
        faces = record["faces"][record["owner"] == part]
        best, corner = on_triangle(vertices(q)[faces], point)
        return np.einsum("k,fka->fa", corner, tracks(faces[best]))
    return dict(mesh=lambda q: {j: (vertices(q), record["faces"][record["owner"] == j]) for j in np.unique(record["owner"])}, carry=carry, vertices=vertices)


def smplx_weights(groups):
    body = c.smplx_body()
    return np.stack([body["weights"][:, list(group)].sum(1) for group in groups], 1)


def distance_weights(rest, labels, count):
    near = np.stack([cKDTree(rest[labels == j]).query(rest)[0] for j in range(count)], 1)
    weights = np.exp(-(near / SKIN_REACH) ** 2)
    return weights / weights.sum(1, keepdims=True)


def hand_gap(scene, vertices, hand):
    held = range(scene["grab"], scene["release"])
    gap = np.array([np.linalg.norm(vertices(f)[hand].mean(0) - scene["hand"][f, :3]) for f in held])
    return dict(median_mm=float(1000 * np.median(gap)), max_mm=float(1000 * gap.max()))


def readout(scene, record, env, completion, meshes, things_poses, person, query, frame_of):
    tracks = record["tracks"]
    pred = np.zeros((c.FRAMES, len(query), 3))
    stats = dict(wrong=0, missed=0)
    hit_points = np.zeros((len(query), 3))
    hit_kind, hit_part = np.full(len(query), -1), np.full(len(query), -1)
    static = static_model([env], meshes)
    fill = static_model([completion], {}) if len(completion[1]) else None
    if fill is not None:
        mj.mj_kinematics(fill[0], fill[1])
    stats["completion"] = 0
    for q in np.unique(frame_of):
        rows = np.flatnonzero(frame_of == q)
        models = (static, person_model(person["mesh"](q)))
        best, kind, index, ray, _ = cast(models, things_poses[q], scene["eye"][q], tracks[q, query[rows]])
        lost = np.flatnonzero(kind < 0)
        if len(lost) and fill is not None:
            geom, dist = np.zeros(len(lost), dtype=np.int32), np.zeros(len(lost))
            mj.mj_multiRay(fill[0], fill[1], scene["eye"][q], ray[lost].ravel(), None, 1, -1, geom, dist, None, len(lost), 100.0)
            found = lost[geom >= 0]
            best[found], kind[found], index[found] = dist[geom >= 0], 0, 0
            stats["completion"] += len(found)
        for r, dist, kd, ix, direction in zip(rows, best, kind, index, ray):
            p = query[r]
            if kd < 0:
                stats["missed"] += 1
                pred[:, r] = scene["eye"][q]
                continue
            point = scene["eye"][q] + dist * direction
            hit_points[r], hit_kind[r], hit_part[r] = point, kd, ix
            truth_kind = {"room": 0, "person": 1}.get(record["cls"][p], 2)
            stats["wrong"] += int(kd != truth_kind or (truth_kind != 0 and ix != record["body"][p]))
            if kd == 0:
                pred[:, r] = point
                continue
            if kd == 1:
                pred[:, r] = person["carry"](ix, point, q)
                continue
            carrier = things_poses[:, ix]
            local = carrier[q, :3, :3].T @ (point - carrier[q, :3, 3])
            pred[:, r] = carrier[:, :3, :3] @ local + carrier[:, :3, 3]
    stats["hit_kind"], stats["hit_part"] = hit_kind, hit_part
    return pred, stats, hit_points


def person_errors(scene, record, k, query, frame_of, pred, stats):
    rows = np.flatnonzero(record["cls"][query] == "person")
    tracks, seen = record["tracks"][:, query[rows]], record["seen"][:k + 1, query[rows]]
    error = np.linalg.norm(pred[:, rows] - tracks, axis=-1)
    depth = np.einsum("fj,fnj->fn", scene["rot"][:, 2], tracks - scene["eye"][:, None])
    pixels = error / np.abs(depth).clip(1e-3) * c.FOCAL
    seen_error = np.where(seen, error[:k + 1], np.nan)
    seen_pixels = np.where(seen, pixels[:k + 1], np.nan)
    q = frame_of[rows]
    return dict(part=record["body"][query[rows]].tolist(), hit_kind=stats["hit_kind"][rows].tolist(), hit_part=stats["hit_part"][rows].tolist(),
                distance=np.linalg.norm(tracks[q, np.arange(len(rows))] - scene["eye"][q], axis=1).tolist(), at_query_mm=(1000 * error[q, np.arange(len(rows))]).tolist(),
                seen_mm=(1000 * np.nanmedian(seen_error, 0)).tolist(), seen_px=np.nanmedian(seen_pixels, 0).tolist(), all_mm=(1000 * np.median(error, 0)).tolist())


def scores(scene, record, k, query, pred):
    tracks, seen = record["tracks"][:, query], record["seen"][:, query]
    to0 = lambda x: (x - scene["eye"][0]) @ scene["rot"][0].T
    world0, pred0 = to0(tracks), to0(pred)
    cam = np.einsum("fij,fnj->fni", scene["rot"], tracks - scene["eye"][:, None])
    given = (np.arange(c.FRAMES) <= k)[:, None]
    reach = np.where(seen & given, cam[..., 2], np.linalg.norm(cam, axis=-1))
    truth = SimpleNamespace(tracks=tracks, visible=seen, given=k + 1, fps=c.FPS, intrinsics=c.intrinsics(c.FRAMES)[0].numpy(), size=(c.SIZE, c.SIZE))
    masks = harness_score.masks(truth, world0)
    masks["seen"] = seen & given
    masks["overall"] = np.ones_like(seen)
    masks["moving_hidden_given"] = masks["hidden_pooled"] & ~masks["static"]
    masks["moving_future"] = ~given & ~masks["static"]
    out = {}
    for group in (*CLASSES, "all_but_person"):
        columns = record["cls"][query] != "person" if group == "all_but_person" else record["cls"][query] == group
        for name, mask in masks.items():
            chosen = mask & columns[None]
            depth = np.abs(cam[..., 2]) if name in harness_score.OFFICIAL else reach
            out[f"{group}/{name}"] = harness_score.apd(pred0, world0, chosen, depth, truth)
            out[f"{group}/{name}_n"] = int(chosen.sum())
    return out


def pick_queries(record, k, rng):
    chosen, frame_of = [], []
    seen_by = record["seen"][:k + 1]
    for group in CLASSES:
        pool = np.flatnonzero((record["cls"] == group) & seen_by.any(0))
        take = rng.choice(pool, min(QUERIES[group], len(pool)), replace=False)
        chosen.append(take)
    query = np.concatenate(chosen)
    return query, seen_by[:, query].argmax(0)


def run_room(job):
    kind, seed, home, room_path = job
    home = Path(home)
    start = time.time()
    rng = np.random.default_rng([seed, 101])
    scene = room_scene(kind, seed, home, c.gso_catalog())
    record = truth(scene, np.load(room_path), home, rng)
    print(f"{scene['name']}: truth built {time.time() - start:.0f} s", flush=True)
    pieces = [c.pieces_for(t["name"], home, "true", None) for t in scene["things"]]
    grid_pieces = [c.pieces_for(t["name"], home, c.PATHS[64], None) for t in scene["things"]]
    grid_meshes = {i: grid_shape(*record["visual"][i]) for i in record["visual"]}
    parts = rigid_parts(scene, record, c.person_matrices(scene["person"][:c.FRAMES], scene["hand"][:c.FRAMES]))
    grid_parts = {j: grid_shape(*closed(v, f)) for j, (v, f) in parts.items()}
    grid_sizes = [c.convex_pieces_of(*grid_parts[j], 0.03)[0] if j in grid_parts else scene["person_sizes"][j] for j in range(len(c.SMPLX_PART_JOINTS))]
    print(f"{scene['name']}: grid shapes {time.time() - start:.0f} s", flush=True)
    scene_tracks = c.points_world(scene, scene["poses"])
    result = dict(person_fit=scene["person_fit"], moving=sorted(record["moving"]), candidates={g: int((record["cls"] == g).sum()) for g in CLASSES})
    for k in scene["cutoffs"]:
        fitted, blind = c.fit_poses(scene, k, scene_tracks)
        world = c.chain_world(scene, fitted, k, pieces)
        true_poses = np.concatenate([fitted, c.play_world(world, k, home)[0]])
        grid_poses = np.concatenate([fitted, c.play_world(dict(c.chain_world(scene, fitted, k, grid_pieces), person_sizes=grid_sizes), k, home)[0]])
        rows_s, hand_s = c.person_guess(scene["person"], scene["hand"], k, True)
        still_world = dict(world, hand=hand_s, person=rows_s, grab=scene["grab"] if k >= scene["grab"] else -1, release=-1)
        still_poses = np.concatenate([fitted, c.play_world(still_world, k, home)[0]])
        corrected, correction = c.clip_correct(scene, fitted, k, home, pieces, scene_tracks, scene["seen"], seed)
        given_frames = c.person_matrices(scene["person"][:c.FRAMES], scene["hand"][:c.FRAMES])
        still_frames = c.person_matrices(rows_s[:c.FRAMES], hand_s[:c.FRAMES])
        query, frame_of = pick_queries(record, k, np.random.default_rng([seed, k]))
        env = {label: environment(record, k, fixed, np.random.default_rng([seed, k, 3])) for label, fixed in (("true", set()), ("wrong_label", {0}))}
        visual = record["visual"]
        rows = {"true": (env["true"], visual, true_poses, rigid_person(parts, given_frames)), "g64": (env["true"], grid_meshes, grid_poses, rigid_person(grid_parts, given_frames)),
                "hold_still": (env["true"], visual, still_poses, rigid_person(parts, still_frames)),
                "wrong_label": (env["wrong_label"], {i: v for i, v in visual.items() if i != 0}, true_poses, rigid_person(parts, given_frames))}
        if corrected is not None:
            rows["search"] = (env["true"], visual, np.concatenate([fitted, corrected[k + 1:]]), rigid_person(parts, given_frames))
        result[k] = dict(blind=blind, correction=correction, queries={g: int((record["cls"][query] == g).sum()) for g in CLASSES})
        for label, ((vertices, triangles, floor, quads, completion), meshes, poses, person) in rows.items():
            pred, stats, hits = readout(scene, record, (vertices, triangles), completion, meshes, poses, person, query, frame_of)
            stats = {n: v for n, v in stats.items() if n not in ("hit_kind", "hit_part")}
            result[k][label] = dict(stats, **scores(scene, record, k, query, pred))
            if label == "true":
                on_room = record["cls"][query] == "room"
                error = np.linalg.norm(hits[on_room] - record["tracks"][frame_of[on_room], query[on_room]], axis=1)
                lowest = [float(1000 * ((visual[i][0] @ scene["poses"][0, i, :3, :3].T + scene["poses"][0, i, :3, 3])[:, 2].min() - floor)) for i in range(len(scene["things"]))]
                result[k]["room"] = dict(surface_cm_median=float(100 * np.median(error)), surface_cm_90=float(100 * np.percentile(error, 90)), surface_cm_max=float(100 * error.max()),
                                         floor_mm=1000 * floor, planes=quads, object_bottom_above_floor_mm=lowest, env_triangles=len(triangles))
        print(f"{scene['name']}: cutoff {k} done {time.time() - start:.0f} s", flush=True)
    return scene["name"], result


def run_skin(job):
    kind, seed, home, room_path = job
    home = Path(home)
    start = time.time()
    scene = room_scene(kind, seed, home, c.gso_catalog())
    record = truth(scene, np.load(room_path), home, np.random.default_rng([seed, 101]))
    print(f"{scene['name']}: truth built {time.time() - start:.0f} s", flush=True)
    pieces = [c.pieces_for(t["name"], home, "true", None) for t in scene["things"]]
    frames = c.person_matrices(scene["person"][:c.FRAMES], scene["hand"][:c.FRAMES])
    parts = rigid_parts(scene, record, frames)
    scene_tracks = c.points_world(scene, scene["poses"])
    first = scene["person_mesh"][0].astype(np.float64)
    people = {"true": rigid_person(parts, frames), "skin_smplx": skin_person(record, smplx_weights(c.SMPLX_GROUPS), frames, first, frames[0]),
              "skin_distance": skin_person(record, distance_weights(first, scene["person_labels"], len(c.SMPLX_GROUPS)), frames, first, frames[0])}
    hand = scene["person_labels"] == len(c.SMPLX_GROUPS) - 1
    palm = parts[len(c.SMPLX_GROUPS) - 1][0].mean(0)
    rigid_gap = np.array([np.linalg.norm(frames[f, -1, :3, :3] @ palm + frames[f, -1, :3, 3] - scene["hand"][f, :3]) for f in range(scene["grab"], scene["release"])])
    result = dict(hand_gap={"true_skinned": hand_gap(scene, lambda f: scene["person_mesh"][f], hand), "rigid": dict(median_mm=float(1000 * np.median(rigid_gap)), max_mm=float(1000 * rigid_gap.max())),
                            **{label: hand_gap(scene, people[label]["vertices"], hand) for label in ("skin_smplx", "skin_distance")}})
    for k in scene["cutoffs"]:
        fitted, _ = c.fit_poses(scene, k, scene_tracks)
        true_poses = np.concatenate([fitted, c.play_world(c.chain_world(scene, fitted, k, pieces), k, home)[0]])
        query, frame_of = pick_queries(record, k, np.random.default_rng([seed, k]))
        vertices, triangles, _, _, completion = environment(record, k, set(), np.random.default_rng([seed, k, 3]))
        result[k] = {}
        for label, person in people.items():
            pred, stats, _ = readout(scene, record, (vertices, triangles), completion, record["visual"], true_poses, person, query, frame_of)
            errors = person_errors(scene, record, k, query, frame_of, pred, stats)
            stats = {n: v for n, v in stats.items() if n not in ("hit_kind", "hit_part")}
            result[k][label] = dict(stats, person_errors=errors, **scores(scene, record, k, query, pred))
        print(f"{scene['name']}: cutoff {k} done {time.time() - start:.0f} s", flush=True)
    return scene["name"], result


def cached_truth(kind, seed, home, room_path, cache):
    path = cache / f"{kind}_{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    scene = room_scene(kind, seed, home, c.gso_catalog())
    scene = {n: v for n, v in scene.items() if n not in ("snapshots", "query")}
    record = truth(scene, np.load(room_path), home, np.random.default_rng([seed, 101]), bones=True)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps((scene, record)))
    return scene, record


def one_mesh(meshes):
    starts = np.cumsum([0] + [len(v) for v, _ in meshes])[:-1]
    return np.concatenate([v for v, _ in meshes]), np.concatenate([f + s for (_, f), s in zip(meshes, starts)])


def bind_pose(scene):
    if scene["person"] is None:
        return np.zeros((0, 3)), np.zeros((0, 4, 4))
    rest = scene["rest"] or c.smplx_body()
    bind = np.tile(np.eye(4), (len(BONE_NAMES), 1, 1))
    bind[:, :3, 3] = rest["joints"][:len(BONE_NAMES)]
    return rest["vertices"].astype(np.float64), bind


def run_skeleton(job):
    kind, seed, home, room_path, cache = job
    home = Path(home)
    start = time.time()
    c.torch.set_num_threads(THREADS)
    scene, record = cached_truth(kind, seed, home, room_path, Path(cache))
    print(f"{scene['name']}: truth ready {time.time() - start:.0f} s", flush=True)
    pieces = [c.pieces_for(t["name"], home, "true", None) for t in scene["things"]]
    bones = scene["skeleton"][:c.FRAMES, :len(BONE_NAMES)]
    parts = rigid_parts(scene, record, bones)
    scene_tracks = c.points_world(scene, scene["poses"])
    groups = [np.flatnonzero(BONE_OF_JOINT == j) for j in range(len(BONE_NAMES))]
    rest, bind = bind_pose(scene)
    people = {"bones": rigid_person(parts, bones), "bones_skin_smplx": skin_person(record, smplx_weights(groups), bones, rest, bind),
              "bones_skin_distance": skin_person(record, distance_weights(rest, record["labels"], len(BONE_NAMES)), bones, rest, bind)}
    people["bones_skin_smplx_fused_room"] = people["bones_skin_smplx"]
    hand = record["labels"] == c.SMPLX_WRIST
    true_room = one_mesh(record["room_meshes"])
    result = dict(names=list(BONE_NAMES), hand_gap={"true_skinned": hand_gap(scene, lambda f: scene["person_mesh"][f], hand),
                                                     **{label: hand_gap(scene, people[label]["vertices"], hand) for label in ("bones_skin_smplx", "bones_skin_distance")}})
    for k in scene["cutoffs"]:
        fitted, _ = c.fit_poses(scene, k, scene_tracks)
        true_poses = np.concatenate([fitted, c.play_world(c.chain_world(scene, fitted, k, pieces), k, home)[0]])
        query, frame_of = pick_queries(record, k, np.random.default_rng([seed, k]))
        vertices, triangles, _, _, completion = environment(record, k, set(), np.random.default_rng([seed, k, 3]))
        result[k] = {}
        for label, person in people.items():
            room = ((vertices, triangles), completion) if label.endswith("fused_room") else (true_room, (np.zeros((0, 3)), np.zeros((0, 3), int)))
            pred, stats, _ = readout(scene, record, *room, record["visual"], true_poses, person, query, frame_of)
            errors = person_errors(scene, record, k, query, frame_of, pred, stats)
            stats = {n: v for n, v in stats.items() if n not in ("hit_kind", "hit_part")}
            result[k][label] = dict(stats, person_errors=errors, **scores(scene, record, k, query, pred))
        print(f"{scene['name']}: cutoff {k} done {time.time() - start:.0f} s", flush=True)
    return scene["name"], result


def cutoff_keys(run):
    return sorted((x for x in run if str(x).isdigit()), key=int)


def print_skin(results, rows):
    for kind in c.LONG_CLIPS:
        runs = [r for name, r in sorted(results.items()) if name.startswith(kind)]
        gaps = {label: [r["hand_gap"][label] for r in runs] for label in runs[0]["hand_gap"]}
        print(f"\n=== {kind}: {len(runs)} seeds; palm-to-hand-box gap while held, median / max mm: " + ", ".join(f"{label} {np.mean([g['median_mm'] for g in v]):.1f} / {max(g['max_mm'] for g in v):.1f}" for label, v in gaps.items()))
        for i, fraction in enumerate(CUT_FRACTIONS):
            at = [r[cutoff_keys(r)[i]] for r in runs]
            print(f"  cutoff {fraction}")
            print(f"    {'person model':30}{'class':10}" + "".join(f"{n:>26}" for n in SKIN_COLUMNS))
            for label in rows:
                for g, n_cols in (("person", ("moving_seen", "moving_hidden_given", "moving_future")), ("moving", ("moving_seen", "moving_hidden_given", "moving_future")), ("resting", ("static",)), ("room", ("static",))):
                    print(f"    {label:30}{g:10}" + "".join(f"{cell([a[label][f'{g}/{n}'] for a in at], [a[label][f'{g}/{n}_n'] for a in at]) if n in n_cols else '':>26}" for n in SKIN_COLUMNS))


def print_person_errors(results, rows, names):
    for kind in c.LONG_CLIPS:
        runs = [r for name, r in sorted(results.items()) if name.startswith(kind)]
        for label in rows:
            e = {n: np.concatenate([np.asarray(r[k][label]["person_errors"][n], dtype=float) for r in runs for k in cutoff_keys(r)]) for n in runs[0][cutoff_keys(runs[0])[0]][label]["person_errors"]}
            wrong = (e["hit_kind"] != 1) | (e["hit_part"] != e["part"])
            print(f"\n=== {kind}, {label}: {len(e['part'])} person queries (all seeds and cutoffs); read on another part or body {wrong.mean():.3f}")
            print(f"  {'part':18}{'share':>7}{'wrong':>7}{'at query mm':>14}{'seen median mm (50/90th)':>28}{'seen px (50/90th)':>20}{'all frames mm (50/90th)':>26}")
            for j, name in enumerate(names):
                m = e["part"] == j
                if m.any():
                    print(f"  {name:18}{m.mean():7.3f}{wrong[m].mean():7.3f}{np.median(e['at_query_mm'][m]):14.1f}{np.nanmedian(e['seen_mm'][m]):14.1f}{np.nanpercentile(e['seen_mm'][m], 90):14.1f}{np.nanmedian(e['seen_px'][m]):10.2f}{np.nanpercentile(e['seen_px'][m], 90):10.2f}{np.median(e['all_mm'][m]):13.1f}{np.percentile(e['all_mm'][m], 90):13.1f}")
            for low, high in DISTANCE_BINS:
                m = (e["distance"] >= low) & (e["distance"] < high)
                if m.any():
                    print(f"  {f'camera {low}-{high} m':18}{m.mean():7.3f}{wrong[m].mean():7.3f}{np.median(e['at_query_mm'][m]):14.1f}{np.nanmedian(e['seen_mm'][m]):14.1f}{np.nanpercentile(e['seen_mm'][m], 90):14.1f}{np.nanmedian(e['seen_px'][m]):10.2f}{np.nanpercentile(e['seen_px'][m], 90):10.2f}{np.median(e['all_mm'][m]):13.1f}{np.percentile(e['all_mm'][m], 90):13.1f}")


def cell(values, counts):
    if sum(counts) < SMALL_CELL:
        return "-"
    return f"{harness_score.mean(values):.3f}+-{harness_score.spread(values):.3f} n={sum(counts)}"


def print_tables(results):
    for kind in c.LONG_CLIPS:
        runs = [r for name, r in sorted(results.items()) if name.startswith(kind)]
        cutoffs = [sorted(int(k) for k in r if str(k).isdigit()) for r in runs]
        print(f"\n=== {kind}: {len(runs)} seeds, {c.FRAMES} frames, cutoffs at {CUT_FRACTIONS} ({cutoffs[0]} for seed 0) ===")
        for i, fraction in enumerate(CUT_FRACTIONS):
            at = [r[cut[i]] if cut[i] in r else r[str(cut[i])] for r, cut in zip(runs, cutoffs)]
            room = [a["room"] for a in at]
            numbers = lambda key: [v for x in room for v in np.ravel(x[key])]
            summary = ", ".join(f"{key} {np.mean(numbers(key)):.2f}" if np.ndim(room[0][key]) == 0 else f"{key} {min(numbers(key), default=0):.1f} to {max(numbers(key), default=0):.1f}" for key in room[0])
            print(f"\ncutoff {fraction} of the clip ({len(at)} seeds); room: {summary}; queries {at[0]['queries']}")
            for title, row, groups in TABLES:
                usable = [a for a in at if row in a]
                if not usable:
                    continue
                print(f"  {title} ({len(usable)} seeds; wrong body {sum(a[row]['wrong'] for a in usable)}, missed {sum(a[row]['missed'] for a in usable)}, read on the completion {sum(a[row].get('completion', 0) for a in usable)})")
                print(f"    {'class':16}" + "".join(f"{n:>26}" for n in COLUMNS))
                for g in groups:
                    print(f"    {g:16}" + "".join(f"{cell([a[row][f'{g}/{n}'] for a in usable], [a[row][f'{g}/{n}_n'] for a in usable]):>26}" for n in COLUMNS))
            print("  shapes, person future given")
            print(f"    {'row':80}{'class':10}" + "".join(f"{n:>26}" for n in SHAPE_COLUMNS))
            for title, row in SHAPE_TABLE:
                for g in ("moving", "resting", "person"):
                    print(f"    {title:80}{g:10}" + "".join(f"{cell([a[row][f'{g}/{n}'] for a in at], [a[row][f'{g}/{n}_n'] for a in at]):>26}" for n in SHAPE_COLUMNS))


def input_video(folder):
    import cv2
    frames = sorted((folder / "frames").glob("*.png"))
    first = cv2.imread(str(frames[0]))
    writer = cv2.VideoWriter(str(folder / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), c.FPS, first.shape[1::-1])
    assert writer.isOpened(), "no mp4 writer"
    for frame in frames:
        writer.write(cv2.imread(str(frame)))
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=str(Path.home() / "data/gso"))
    p.add_argument("--out", required=True)
    p.add_argument("--room", required=True)
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--print", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--skin", action="store_true")
    p.add_argument("--bones", action="store_true")
    args = p.parse_args()
    c.set_clip_length(SECONDS)
    if args.bones:
        if not args.print:
            jobs = [(kind, seed, args.home, args.room, str(Path(args.out, "cache"))) for seed in range(args.seeds) for kind in c.LONG_CLIPS]
            with Pool(args.workers, maxtasksperchild=1) as pool:
                Path(args.out, "skeleton_check.json").write_text(json.dumps(dict(pool.imap_unordered(run_skeleton, jobs)), default=str))
        results = json.loads(Path(args.out, "skeleton_check.json").read_text())
        print_skin(results, BONE_ROWS)
        return print_person_errors(results, BONE_ROWS, BONE_NAMES)
    if args.print and args.skin:
        results = json.loads(Path(args.out, "skin_check.json").read_text())
        print_skin(results, SKIN_ROWS)
        return print_person_errors(results, SKIN_ROWS, PART_NAMES)
    if args.print:
        return print_tables(json.loads(Path(args.out, "room_check.json").read_text()))
    if args.video:
        for kind in c.LONG_CLIPS:
            input_video(Path(args.out) / f"{kind}_0")
        return
    jobs = [(kind, seed, args.home, args.room) for seed in range(args.seeds) for kind in c.LONG_CLIPS]
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = dict(pool.imap_unordered(run_skin if args.skin else run_room, jobs))
    Path(args.out, "skin_check.json" if args.skin else "room_check.json").write_text(json.dumps(results, default=str))
    if not args.skin:
        return print_tables(results)
    print_skin(results, SKIN_ROWS)
    print_person_errors(results, SKIN_ROWS, PART_NAMES)


if __name__ == "__main__":
    main()
