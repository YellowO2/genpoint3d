import argparse
import csv
import json
import os
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from genpoint3d.harness.clips import ADT_FPS, adt_files, adt_without_depth
from genpoint3d.harness.score import STATIC_M, apd, mean, spread, to_first_camera, transform

CLIPS = os.path.expanduser("~/data/adt/clips")
RAW = os.path.expanduser("~/data/adt/raw")
CUTOFFS = (0.25, 0.5, 0.75)
HORIZONS = (0.2, 0.5, 1.0, 2.0)
MARGIN_M = 0.01
LOCAL_SPREAD_M = 0.01
INSIDE_SHARE = 0.9
PERSON_M = 0.15
MOVING_NOW_M = 0.01
MOVING_NOW_S = 0.5
MOVES_LATER_M = 0.02
SPEED_FRAMES = 3
DOSES = (("clean", 0.0), ("position_cm", 1.0), ("position_cm", 3.0), ("position_cm", 10.0), ("rotation_deg", 5.0),
         ("rotation_deg", 20.0))
SEARCH = 60


def recording(clip_name):
    seq, chunk = clip_name.rsplit("_", 1)
    folder = [f for f in os.listdir(RAW) if f.startswith(seq + "_")]
    if len(folder) != 1:
        raise ValueError(f"{clip_name}: recording folders {folder}")
    return os.path.join(RAW, folder[0]), int(chunk)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def rgb_times(folder):
    with open(os.path.join(folder, "2d_bounding_box.csv")) as f:
        next(f)
        seen = np.array(sorted({int(line.split(",")[2]) for line in f if line.startswith("214-1,")}), np.float64)
    step = np.median(np.diff(seen))
    return seen[0] + step * np.arange(round((seen[-1] - seen[0]) / step) + 1)


def pose_matrix(t, q_xyzw):
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(q_xyzw).as_matrix()
    T[:, :3, 3] = t
    return T


def interpolate(times, poses, at):
    if at.min() < times[0] or at.max() > times[-1]:
        return None
    rot = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(at).as_matrix()
    out = np.tile(np.eye(4), (len(at), 1, 1))
    out[:, :3, :3] = rot
    out[:, :3, 3] = np.stack([np.interp(at, times, poses[:, :3, 3][:, k]) for k in range(3)], -1)
    return out


def device_path(folder):
    r = rows(os.path.join(folder, "aria_trajectory.csv"))
    times = np.array([int(x["tracking_timestamp_us"]) * 1000 for x in r], np.float64)
    return times, pose_matrix(np.array([[float(x[f"t{a}_world_device"]) for a in "xyz"] for x in r]),
                              np.array([[float(x[f"q{a}_world_device"]) for a in "xyzw"] for x in r]))


def camera_fit(T_wd, c2w):
    R_dc = np.einsum("tji,tjk->tik", T_wd[:, :3, :3], c2w[:, :3, :3])
    t_dc = np.einsum("tji,tj->ti", T_wd[:, :3, :3], c2w[:, :3, 3] - T_wd[:, :3, 3])
    mean_R = Rotation.from_matrix(R_dc).mean()
    turn = np.degrees(np.linalg.norm((Rotation.from_matrix(R_dc) * mean_R.inv()).as_rotvec(), axis=-1))
    return np.median(turn), np.median(np.linalg.norm(t_dc - np.median(t_dc, 0), axis=-1))


def frame_times(folder, chunk, c2w):
    times = rgb_times(folder)
    device = device_path(folder)
    best = None
    for shift in range(-SEARCH, SEARCH + 1):
        start = 300 * chunk + shift
        if start < 0 or start + 300 > len(times):
            continue
        at = times[start:start + 300]
        T_wd = interpolate(*device, at)
        if T_wd is None:
            continue
        fit = camera_fit(T_wd, c2w)
        if best is None or fit[0] < best[1][0]:
            best = (shift, fit, at)
    return best


def objects(folder, at):
    info = json.load(open(os.path.join(folder, "instances.json")))
    boxes = {int(x["object_uid"]): np.array([float(x[k]) for k in list(x)[2:]]).reshape(3, 2) for x in rows(os.path.join(folder, "3d_bounding_box.csv"))}
    static, path = {}, {}
    for x in rows(os.path.join(folder, "scene_objects.csv")):
        uid, ts = int(x["object_uid"]), int(x["timestamp[ns]"])
        pose = [float(x[f"t_wo_{a}[m]"]) for a in "xyz"] + [float(x[f"q_wo_{a}"]) for a in "xyzw"]
        if ts == -1:
            static[uid] = pose
        else:
            path.setdefault(uid, []).append((ts, pose))
    out = {}
    for uid, p in static.items():
        out[uid] = np.broadcast_to(pose_matrix(np.array([p[:3]]), np.array([p[3:]])), (len(at), 4, 4))
    for uid, seq in path.items():
        seq.sort()
        ts = np.array([s[0] for s in seq], np.float64)
        P = np.array([s[1] for s in seq])
        poses = interpolate(ts, pose_matrix(P[:, :3], P[:, 3:]), at)
        if poses is not None:
            out[uid] = poses
    return {uid: (T, boxes[uid], info[str(uid)]) for uid, T in out.items() if uid in boxes}


def skeleton_joints(folder, at):
    files = [f for f in os.listdir(folder) if f.startswith("Skeleton_") and f.endswith(".json")]
    joints = []
    for f in files:
        frames = json.load(open(os.path.join(folder, f)))["frames"]
        ts = np.array([fr["timestamp_ns"] for fr in frames], np.float64)
        pts = np.array([np.concatenate([fr["joints"], fr["markers"]]) for fr in frames])
        joints.append(pts[np.clip(np.searchsorted(ts, at), 0, len(ts) - 1)])
    return np.concatenate(joints, 1) if joints else None


def assign(world, objs, joints):
    T, N, _ = world.shape
    best_uid = np.zeros(N, np.int64)
    best_spread = np.full(N, np.inf)
    for uid, (poses, box, _) in objs.items():
        inv = np.linalg.inv(poses)
        local = transform(world, inv)
        inside = ((local >= box[:, 0] - MARGIN_M) & (local <= box[:, 1] + MARGIN_M)).all(-1).mean(0) >= INSIDE_SHARE
        wobble = np.linalg.norm(local - np.median(local, 0), axis=-1).max(0)
        take = inside & (wobble < LOCAL_SPREAD_M) & (wobble < best_spread)
        best_uid[take], best_spread[take] = uid, wobble[take]
    person = np.zeros(N, bool)
    if joints is not None:
        gap = np.stack([np.linalg.norm(world[t][:, None] - joints[t][None], axis=-1).min(-1) for t in range(T)])
        person = (best_uid == 0) & (np.median(gap, 0) < PERSON_M)
    return best_uid, person


def forecasts(world, c2w, w2c, c):
    last = world[c - 1]
    step = (world[c - 1] - world[c - 1 - SPEED_FRAMES]) / SPEED_FRAMES
    ahead = np.arange(len(world) - c + 1)[:, None, None]
    hold, speed, camera = world.copy(), world.copy(), world.copy()
    hold[c:] = last
    speed[c:] = last + ahead[1:] * step
    camera[c:] = transform(np.broadcast_to(transform(last, w2c[c - 1]), (len(world) - c, *last.shape)), c2w[c:])
    return {"hold_still_in_world": hold, "constant_speed": speed, "fixed_to_camera_true_future_camera_upper_bound": camera}


def drifted(world, uid, objs, c, kind, size, rng):
    out = world.copy()
    k = np.arange(1, len(world) - c + 1) / ADT_FPS
    for o in np.unique(uid[uid != 0]):
        poses, box, _ = objs[o]
        pts = uid == o
        local = transform(world[c - 1, pts], np.linalg.inv(poses[c - 1]))
        centre = box.mean(1)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = np.eye(3)[None].repeat(len(k), 0)
        shift = np.zeros((len(k), 3))
        if kind == "position_cm":
            shift = k[:, None] * axis * size / 100
        if kind == "rotation_deg":
            R = Rotation.from_rotvec(k[:, None] * axis * np.radians(size)).as_matrix()
        moved = np.einsum("tij,nj->tni", R, local - centre) + centre
        out[c:, pts] = transform(moved, poses[c:]) + shift[:, None]
    return out


def horizon_scores(pred_world, world_first, truth, w2c, mask, c):
    pred = transform(pred_world, w2c[0])
    reach = np.linalg.norm(truth.tracks, axis=-1)
    out = []
    for h in HORIZONS:
        t = c - 1 + round(h * ADT_FPS)
        m = np.zeros_like(mask)
        m[t] = mask[t]
        out.append(apd(pred, world_first, m, reach, truth))
    return out


def run_clip(path):
    name = os.path.basename(path)[:-4]
    _, truth = adt_without_depth(*adt_files(path)[:2])
    w2c = truth.world_to_cam
    c2w = np.linalg.inv(w2c)
    world = transform(truth.tracks, c2w)
    folder, chunk = recording(name)
    shift, (turn_deg, offset_m), at = frame_times(folder, chunk, c2w)
    objs = objects(folder, at)
    uid, person = assign(world, objs, skeleton_joints(folder, at))
    T = len(world)
    world_first = to_first_camera(truth.tracks, w2c)
    moving = np.linalg.norm(world_first - np.median(world_first, 0), axis=-1).max(0) >= STATIC_M
    dynamic = np.array([u != 0 and objs[u][2]["motion_type"] == "dynamic" for u in uid])
    counts = {"queries": len(uid), "dynamic_object": int(dynamic.sum()), "static_object": int(((uid != 0) & ~dynamic).sum()),
              "person": int(person.sum()), "none": int(((uid == 0) & ~person).sum()), "moving": int(moving.sum()),
              "moving_on_dynamic": int((moving & dynamic).sum()), "moving_person": int((moving & person).sum()),
              "moving_none": int((moving & (uid == 0) & ~person).sum()),
              "moving_objects": len(np.unique(uid[moving & dynamic]))}
    res = {"name": name, "shift": shift, "turn_deg": turn_deg, "offset_m": offset_m, "counts": counts, "cut": []}
    for share in CUTOFFS:
        c = round(T * share)
        moving_now = np.linalg.norm(world[c - 1] - world[c - 1 - round(MOVING_NOW_S * ADT_FPS)], axis=-1) > MOVING_NOW_M
        later = np.linalg.norm(world[c:] - world[c - 1], axis=-1).max(0) > MOVES_LATER_M
        group = np.where(moving_now, "in_hand", np.where(later, "starts_later", "at_rest"))
        frames = Counter({g: int(((group == g) & moving).sum()) * (T - c) for g in ("at_rest", "in_hand", "starts_later")})
        mask = np.broadcast_to(moving, world.shape[:2])
        guesses = forecasts(world, c2w, w2c, c)
        scores = {f: horizon_scores(p, world_first, truth, w2c, mask, c) for f, p in guesses.items()}
        for f, p in guesses.items():
            scores[f + " | in_hand"] = horizon_scores(p, world_first, truth, w2c, mask & (group == "in_hand"), c)
        on_object = mask & dynamic
        rng = np.random.default_rng([zlib.crc32(name.encode()), c])
        dose = {f"{k} {s:g}": horizon_scores(drifted(world, np.where(dynamic, uid, 0), objs, c, k, s, rng), world_first, truth, w2c, on_object, c)
                for k, s in DOSES}
        for f, p in guesses.items():
            dose[f + " (same points)"] = horizon_scores(p, world_first, truth, w2c, on_object, c)
        res["cut"].append({"c": c, "frames": frames, "scores": scores, "dose": dose})
    return res


def report(per_clip, key):
    labels = per_clip[0]["cut"][0][key].keys()
    print(f"{'':58}" + "".join(f"{f'{h:g} s':>16}" for h in HORIZONS))
    for label in labels:
        cells = []
        for i in range(len(HORIZONS)):
            v = [np.nanmean([cut[key][label][i] for cut in r["cut"]]) for r in per_clip]
            cells.append(f"{mean(v):.3f}+-{spread(v):.3f}")
        print(f"{label:58}" + "".join(f"{x:>16}" for x in cells))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    paths = sorted(os.path.join(CLIPS, f) for f in os.listdir(CLIPS) if f.endswith(".npz"))
    with Pool(args.workers) as pool:
        per_clip = pool.map(run_clip, paths)
    print("clip  frame_shift  camera_match(deg, m)  " + "  ".join(per_clip[0]["counts"]))
    for r in per_clip:
        print(r["name"], r["shift"], f"{r['turn_deg']:.3f} {r['offset_m']:.4f}", "  ".join(str(v) for v in r["counts"].values()))
    for i, share in enumerate(CUTOFFS):
        total = sum((r["cut"][i]["frames"] for r in per_clip), Counter())
        n = sum(total.values())
        print(f"cutoff {share}: future moving point-frames {n}: " + ", ".join(f"{g} {v / n:.3f}" for g, v in total.items()))
    print("forecasts, future APD of moving points by horizon (mean over cutoffs, then clips)")
    report(per_clip, "scores")
    print("dose test, points on moving dynamic objects")
    report(per_clip, "dose")


if __name__ == "__main__":
    main()
