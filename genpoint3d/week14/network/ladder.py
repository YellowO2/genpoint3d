import argparse
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull

from genpoint3d.data.clips import MODES, lifted, load, split, stream, with_inputs, with_mode
from genpoint3d.evaluate.score import STATIC_M, before_body_seen, gaps, masks, paired, score, summary, table, to_first_camera, transform
from genpoint3d.week14.model import Model
from genpoint3d.week14.network.physics import Matter, played
from genpoint3d.week14.train.data import mujoco_clip
from genpoint3d.week14.train.tools.regress import _carried, object_places

ROBUST, FRESH = 3, 30.0
HIDDEN = ("moving_hidden_short", "moving_hidden_long")
MIN_POINTS = 30
MOVING_TURN_DEG, WRONG_DEG = 5.0, 30.0


def depth_started(path, mode):
    clip, truth = with_inputs(path, "true")
    return with_mode(replace(clip, query_xyz=lifted(clip)), truth, mode)


def at_scale_one(pred, truth):
    return score(pred, truth.visible, truth.world_to_cam, truth, "true", False)


def turn_error_deg(R, true_R):
    relative = np.einsum("...ij,...kj->...ik", R, true_R)
    return np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def pose_errors(poses, true, seen):
    moving = (np.linalg.norm(true[:, :, :3, 3] - true[:1, :, :3, 3], axis=-1).max(0) > STATIC_M) | \
             (turn_error_deg(true[..., :3, :3], true[:1, :, :3, :3]).max(0) > MOVING_TURN_DEG)
    turn = turn_error_deg(poses[..., :3, :3], true[..., :3, :3])[:, moving]
    move = 100 * np.linalg.norm(poses[..., :3, 3] - true[..., :3, 3], axis=-1)[:, moving]
    return turn.ravel(), move.ravel(), seen[:, moving].ravel()


def pose_report(errors):
    print(f"pose error of moving bodies against the true pose (body-frames; over {WRONG_DEG:.0f} deg is a wrong turn)")
    for name, parts in errors.items():
        turn, move, seen = (np.concatenate(x) for x in zip(*parts))
        for where, mask in (("seen", seen), ("hidden", ~seen)):
            print(f"  {name:30s} {where:6s} {len(parts):2d} clips {int(mask.sum()):6d} body-frames: turn median {np.median(turn[mask]):5.1f} deg, "
                  f"over {WRONG_DEG:.0f} deg {np.mean(turn[mask] > WRONG_DEG):4.0%}; move median {np.median(move[mask]):5.1f} cm, "
                  f"over 5 cm {np.mean(move[mask] > 5):4.0%}", flush=True)


def tracks(clip, truth, mj, poses):
    world = transform(clip.query_xyz, np.linalg.inv(truth.world_to_cam[0]))
    px = np.floor(clip.query_xy).astype(int)
    label = mj.seg[clip.query_t, px[:, 1], px[:, 0]]
    out = np.repeat(world[None], clip.length, 0)
    for k, b in enumerate(mj.drawn):
        rows = np.flatnonzero(label == mj.segment[b])
        if not len(rows):
            continue
        at = poses[clip.query_t[rows], k]
        local = np.einsum("nji,nj->ni", at[:, :3, :3], world[rows] - at[:, :3, 3])
        out[:, rows] = np.einsum("tij,nj->tni", poses[:, k, :3, :3], local) + poses[:, None, k, :3, 3]
    return transform(out, truth.world_to_cam[0])


def seen_bodies(mj, T):
    return np.array([[binary_erosion(mj.seg[t] == mj.segment[b]).sum() >= MIN_POINTS for b in mj.drawn] for t in range(T)])


def as_pose(R, shift):
    out = np.tile(np.eye(4), (*R.shape[:-2], 1, 1))
    out[..., :3, :3], out[..., :3, 3] = R, shift
    return out


class Arm:
    def __init__(self, mj, body_of, how, shape):
        self.mj, self.body_of, self.how, self.shape = mj, body_of, how, shape

    def to_body(self, R, shift, ok):
        first = ok.float().argmax(0)
        out = []
        for k in range(ok.shape[1]):
            f, b = int(first[k]), self.body_of[k]
            out.append(np.linalg.inv(as_pose(R[f, k], shift[f, k])) @ self.mj.pose[f, b] if b >= 0 else np.eye(4))
        return np.stack(out), first

    def __call__(self, R, shift, ok, centre, fall, noise, radius, shape, body):
        R64, shift64, ok0 = R[0].double().numpy(), shift[0].double().numpy(), ok[0]
        S, first = self.to_body(R64, shift64, ok0)
        if self.how.startswith("true_seen"):
            T = ok0.shape[0]
            seen = seen_bodies(self.mj, T)
            truth = np.stack([self.mj.pose[:T, b] if b >= 0 else np.tile(np.eye(4), (T, 1, 1)) for b in self.body_of], 1)
            M = truth @ np.linalg.inv(S)
            R, shift = torch.from_numpy(M[..., :3, :3]).float()[None], torch.from_numpy(M[..., :3, 3]).float()[None]
            started = torch.arange(T)[:, None] >= first[None]
            ok = (torch.from_numpy(seen[:, [max(b, 0) for b in self.body_of]]) & started & torch.tensor(self.body_of >= 0))[None]
        if self.how.endswith("law"):
            return _carried(R, shift, ok, centre, fall, noise, radius)
        com, matter = self.matter(S, shape[0].double(), body[0])
        R, shift, has = played(matter, com, R[0].double(), shift[0].double(), ok[0], noise[0].double(), self.mj.fps)
        return R[None].float(), shift[None].float(), has[None]

    def matter(self, S, shape, body):
        mj, K = self.mj, len(self.body_of)
        com, corners, inertia, rows = [], [], [], [b if b >= 0 else 0 for b in self.body_of]
        for k, b in enumerate(rows):
            turn = torch.from_numpy(S[k, :3, :3])
            c = turn @ torch.from_numpy(mj.centre_of_mass[b]) + torch.from_numpy(S[k, :3, 3])
            if self.shape == "true_shape":
                hull = (torch.from_numpy(mj.hull[b] - mj.centre_of_mass[b]) @ turn.T)
            else:
                mine = shape[body[k] > 0].numpy()
                hull = torch.from_numpy(mine[ConvexHull(mine, qhull_options="QJ").vertices]) - c if len(mine) > 3 else torch.zeros(0, 3, dtype=torch.float64)
            com.append(c), corners.append(hull), inertia.append(turn @ torch.from_numpy(mj.inertia[b]) @ turn.T)
        most = max(1, max(len(h) for h in corners))
        padded = torch.zeros(K, most, 3, dtype=torch.float64)
        real = torch.zeros(K, most, dtype=torch.bool)
        for k, h in enumerate(corners):
            padded[k, :len(h)], real[k, :len(h)] = h, True
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
        return torch.stack(com), Matter(padded, real, t(mj.mass[rows]), torch.stack(inertia), t(mj.friction[rows] * mj.floor_friction),
                                        t(mj.bounce[rows] * mj.floor_bounce), mj.floor_z, t(mj.gravity))

ARMS = ("law", "physics_true_shape", "physics_seen_hull", "true_seen_law", "true_seen_physics")
NET_ARMS = ARMS + ("true_groups_law", "true_groups_physics")
FIT = ("pos", "q", "groups", "member", "seen", "tips", "fall")


def harness_labels(clip, mj):
    px = np.floor(clip.query_xy).astype(int)
    label = mj.seg[clip.query_t, px[:, 1], px[:, 0]]
    out = np.full(len(label), -1)
    for k, b in enumerate(mj.drawn):
        out[label == mj.segment[b]] = k
    return out


def tracker_chunks(saved, clip, truth, mj):
    n = len(clip.query_t)
    world = transform(np.concatenate([saved["harness"], saved["tracks"]], 1), np.linalg.inv(truth.world_to_cam[0]))
    body = np.concatenate([harness_labels(clip, mj), saved["body"]])
    t = torch.from_numpy
    fit = dict(pos=t(world).float()[None], q=t(np.concatenate([clip.query_t, saved["query_t"]])).long()[None],
               groups=torch.eye(len(mj.drawn) + 1)[t(body)][None], member=t(body >= 0)[None],
               seen=t(np.concatenate([saved["harness_visible"], saved["visible"]], 1)).float()[None], robust=ROBUST, fresh=FRESH,
               tips=None, fall=t(mj.gravity).float()[None] / mj.fps ** 2)
    return saved["harness"], [dict(fit=fit, body=body, at=np.arange(n), idx=np.arange(n))]


def net_chunks(saved, clip, truth, mj):
    to_world = torch.from_numpy(np.linalg.inv(truth.world_to_cam[0])).float() if mj else torch.eye(4)
    label = harness_labels(clip, mj) if mj else None
    out = []
    for j in range(int(saved["chunks"])):
        fit = {k: torch.from_numpy(saved[f"{k}{j}"])[None] for k in FIT if saved[f"{k}{j}"].size}
        fit = {"tips": None, **fit, "robust": int(saved["robust"]), "fresh": float(saved["fresh"])}
        place = lambda x: x @ to_world[:3, :3].T + to_world[:3, 3]
        fit["pos"], fit["fall"] = place(fit["pos"]), fit["fall"] @ to_world[:3, :3].T
        if fit["tips"] is not None:
            fit["tips"] = place(fit["tips"])
        asked, idx = saved[f"asked{j}"], saved[f"idx{j}"]
        body = np.full(len(asked), -1)
        if mj:
            body[asked] = label[idx]
        out.append(dict(fit=fit, body=body, at=np.flatnonzero(asked), idx=idx))
    return saved["pred"], out


def run_arm(how, chunk, mj):
    fit, body = dict(chunk["fit"]), chunk["body"]
    if how.startswith("true_groups"):
        fit["groups"], fit["member"] = torch.eye(len(mj.drawn) + 1)[torch.from_numpy(body)][None], torch.from_numpy(body >= 0)[None]
    out, _, bodies = object_places(**fit)
    if how == "law" and mj is None:
        return out[0].double().numpy(), None
    which = bodies.which[0].numpy()
    body_of = np.array([np.bincount(body[(which == k) & (body >= 0)]).argmax() if ((which == k) & (body >= 0)).any() else -1
                        for k in range(bodies.turn.shape[2])])
    arm = Arm(mj, body_of, how.replace("true_groups_", ""), "seen_hull" if "seen_hull" in how else "true_shape")
    out, _, bodies = object_places(**fit, play=arm)
    R, shift = bodies.turn[0].double().numpy(), bodies.shift[0].double().numpy()
    S, first = arm.to_body(R, shift, bodies.fitted[0])
    poses = mj.pose[:len(R), mj.drawn].copy()
    for k, b in enumerate(body_of):
        if b >= 0:
            P = as_pose(R[:, k], shift[:, k]) @ S[k]
            P[:int(first[k])] = P[int(first[k])]
            poses[:, b] = P
    return out[0].double().numpy(), poses


def scored(args, path):
    torch.set_num_threads(1)
    saved = np.load(args.tracks / f"{path.name}.npz")
    tracker = "harness" in saved
    clip, truth = depth_started(path, args.mode) if tracker else load(path, "true", args.mode)
    mj = mujoco_clip.load(path, args.gso) if (path / "manifest.json").exists() else None
    guess, chunks = (tracker_chunks if tracker else net_chunks)(saved, clip, truth, mj)
    T = clip.length
    truth_world = to_first_camera(truth.tracks, truth.world_to_cam)
    hidden = np.logical_or.reduce([masks(truth, truth_world)[m] for m in HIDDEN]) & ~before_body_seen(truth)
    near = lambda p: np.linalg.norm(p - truth_world, axis=-1)
    name = "tapip3d" if tracker else "net"
    rows, errors, nearer = {name: at_scale_one(guess, truth)}, {}, {}
    arms = ARMS if tracker else NET_ARMS if mj else ("law",)
    if mj:
        true_pose, seen_b = mj.pose[:T, mj.drawn], seen_bodies(mj, T)
    for how in arms:
        pred, errors[how] = guess.copy(), []
        for chunk in chunks:
            out, poses = run_arm(how, chunk, mj)
            pred[:, chunk["idx"]] = out[:T, chunk["at"]] if not mj else transform(out[:T, chunk["at"]], truth.world_to_cam[0])
            if poses is not None:
                errors[how].append(pose_errors(poses, true_pose, seen_b))
        rows[how] = at_scale_one(pred, truth)
        d_arm, d_guess = near(pred)[hidden], near(guess)[hidden]
        nearer[how] = (int((d_arm < d_guess).sum()), int((d_arm > d_guess).sum()), int(hidden.sum()))
    if mj:
        rows["true poses"] = at_scale_one(tracks(clip, truth, mj, true_pose), truth)
    print(path.name, {k: round(v["moving_seen"], 3) for k, v in rows.items()}, flush=True)
    return path.name, rows, errors, nearer


def save_net(args, paths):
    model = Model()
    for clip, truth in stream(paths, "true", args.mode):
        model.kept = []
        pred, visible = model.predict(clip)
        out = dict(pred=pred, visible=visible, chunks=len(model.kept), robust=model.net.fit_robust, fresh=model.net.fit_fresh)
        for j, (i, fit, asked) in enumerate(model.kept):
            out.update({f"idx{j}": i.numpy(), f"asked{j}": asked.numpy()})
            out.update({f"{k}{j}": np.zeros(0) if fit[k] is None else fit[k][0].numpy() for k in FIT})
        np.savez(args.tracks / f"{clip.name}.npz", **out)
        print(clip.name, len(model.kept), "chunks", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--gso", type=Path)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--split", help="the harness split of --clips to take, else every clip folder in it")
    p.add_argument("--first", type=int)
    p.add_argument("--save-net", action="store_true")
    p.add_argument("--mode", default="tracking", choices=MODES)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    paths = split(args.clips, args.split) if args.split else sorted(d for d in args.clips.iterdir() if (d / "manifest.json").exists())
    paths = [d for d in paths[:args.first] if not args.only or d.name in args.only]
    if args.save_net:
        args.tracks.mkdir(parents=True, exist_ok=True)
        return save_net(args, paths)
    paths = [d for d in paths if (args.tracks / f"{d.name}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(partial(scored, args), paths))
    rows = list(done[0][1])
    guess, arms = rows[0], [r for r in rows[1:] if r in NET_ARMS]
    print(f"{len(done)} clips, true inputs, mode {args.mode}, scale 1, {guess}'s points\n"
          + table({a: summary([d[1][a] for d in done]) for a in rows}))
    for base in [guess]:
        print(gaps({f"{a} minus {base}, paired": paired({d[0]: d[1][a] for d in done}, {d[0]: d[1][base] for d in done})
                    for a in arms}))
    print(f"hidden moving point-frames: share where the body's place is nearer the truth than {guess}'s guess / farther")
    for a in arms:
        win, lose, total = (sum(d[3][a][i] for d in done) for i in range(3))
        print(f"  {a:20s} {win / total:.0%} / {lose / total:.0%} of {total}")
    named = [a for a in arms if done[0][2].get(a)]
    if named:
        pose_report({a: [e for d in done for e in d[2][a]] for a in named})


if __name__ == "__main__":
    main()
