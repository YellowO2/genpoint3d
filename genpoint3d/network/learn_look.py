"""Step 2, learning the look through the coded physics: one clip to overfit, or train clips with val clips scored by the
harness against fit and play and TAPIP3D."""

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from genpoint3d.harness.clips import MODES
from genpoint3d.harness.score import gaps, paired, summary, table, transform
from genpoint3d.network.appearance import Appearance
from genpoint3d.network.check_fit_and_play import at_scale_one, loaded, median_scaled
from genpoint3d.network.fit_and_play import SHAPES, body_poses, matter_of, seen_points, tracks
from genpoint3d.network.look import Look
from genpoint3d.network.physics import State, frame_on
from genpoint3d.train.data import mujoco_clip
from genpoint3d.train.tools.kabsch import turn_matrix, turn_vector

LOOK_POINTS, LOSS_POINTS, CORNERS = 256, 256, 64
CLIP_GRAD = 1.0
WRONG_TURN_DEG = 45.0


@dataclass
class Prepared:
    clip: object
    truth: object
    mj: object
    seen: np.ndarray
    points: np.ndarray
    real: np.ndarray
    first: np.ndarray
    surface: np.ndarray
    matter: object
    com: np.ndarray
    measured_pose: np.ndarray
    measured: np.ndarray
    gaps: np.ndarray
    plain_poses: np.ndarray


def f64(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def prepare(args, path):
    torch.set_num_threads(1)
    cached = args.cache / f"{path.name}.pkl"
    if cached.exists():
        return pickle.loads(cached.read_bytes())
    clip, truth = loaded(path, args.depth, "depth", not args.raw_depth, args.mode)
    mj = mujoco_clip.load(path, args.gso)
    poses, first, said = body_poses(clip, truth, mj, clip.depth, SHAPES["true_shape"], appearance=Appearance("cuda"))
    plain, _, _ = body_poses(clip, truth, mj, clip.depth, SHAPES["true_shape"])
    drawn = mj.drawn
    cam_to_world = np.linalg.inv(truth.world_to_cam)
    rng = np.random.default_rng(0)
    seen = said["measured"] | (np.arange(clip.length)[:, None] == first[None])
    points = np.zeros((clip.length, len(drawn), LOOK_POINTS, 3))
    real = np.zeros((clip.length, len(drawn), LOOK_POINTS), bool)
    for t, k in zip(*np.nonzero(seen)):
        p, _ = seen_points(mj.seg[t] == mj.segment[drawn[k]], clip.depth[t], clip.intrinsics, cam_to_world[t], rng)
        p = p[rng.choice(len(p), min(LOOK_POINTS, len(p)), replace=False)]
        points[t, k, :len(p)], real[t, k, :len(p)] = p, True
    surface = np.stack([mj.surface[b][rng.choice(len(mj.surface[b]), LOSS_POINTS, replace=False)] for b in drawn])
    matter = matter_of(mj, drawn, [h[rng.choice(len(h), min(CORNERS, len(h)), replace=False)] for h in (mj.hull[b] for b in drawn)])
    out = Prepared(replace(clip, frames=None, depth=None), truth, replace(mj, seg=mj.seg.astype(np.uint8)), seen, points, real, first, surface, matter,
                   mj.centre_of_mass[drawn], poses, said["measured"], said["gaps"], plain)
    cached.write_bytes(pickle.dumps(out))
    print(path.name, "prepared", flush=True)
    return out


def queries(c: Prepared):
    world = transform(c.clip.query_xyz, np.linalg.inv(c.truth.world_to_cam[0]))
    px = np.floor(c.clip.query_xy).astype(int)
    label = c.mj.seg[c.clip.query_t, px[:, 1], px[:, 0]]
    body = np.full(len(label), -1)
    for k, b in enumerate(c.mj.drawn):
        body[label == c.mj.segment[b]] = k
    return world, body


def unrolled(look, c: Prepared, learn, chunk_frames, speed_weight, near, anchor=None):
    mj, seen, first = c.mj, c.seen, c.first
    T, B = seen.shape
    true = f64(mj.pose[:, mj.drawn])
    true_speed, true_spin = f64(mj.centre_speed[:, mj.drawn]), f64(mj.spin[:, mj.drawn])
    measured_pose = f64(c.measured_pose)
    eye = f64(np.stack([np.eye(3)] * B))
    s = State(eye, torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, 3, dtype=torch.float64),
              torch.zeros(B, dtype=torch.float64))
    memory = torch.zeros(B, look.memory.hidden_size)
    push, twist = torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, 3, dtype=torch.float64)
    surface, com = f64(c.surface), f64(c.com)
    last = torch.zeros(B, dtype=torch.float64)
    count = sum(T - f for f in first if f >= 0)
    if anchor is not None:
        asked, of = queries(c)
        keep = of >= 0
        asked, of, asked_t = asked[keep], of[keep], c.clip.query_t[keep]
        at, truly_at = anchor[asked_t, of], mj.pose[asked_t, mj.drawn[of]]
        anchored = f64(np.einsum("nji,nj->ni", at[:, :3, :3], asked - at[:, :3, 3]))
        truly_anchored = f64(np.einsum("nji,nj->ni", truly_at[:, :3, :3], asked - truly_at[:, :3, 3]))
        com_of, of_t = com[torch.from_numpy(of)], torch.from_numpy(of)
        tracked = sum(T - first[k] - 1 for k in of)
    total, chunk, parts = 0.0, 0.0, np.zeros(3)
    poses = torch.zeros(T, B, 4, 4, dtype=torch.float64)
    for t in range(T):
        if t:
            s = frame_on(c.matter, s, mj.fps, push, twist)
        starts = torch.from_numpy(first == t)
        if starts.any():
            R0 = true[t, :, :3, :3]
            c0 = (R0 @ com[..., None])[..., 0] + true[t, :, :3, 3]
            w = starts[:, None]
            s = State(torch.where(w[..., None], R0, s.turn), torch.where(w, c0, s.centre), torch.where(w, 0.0, s.speed),
                      torch.where(w, 0.0, s.spin), torch.where(starts, 1.0, s.awake))
            last = torch.where(starts, float(t), last)
        if t % chunk_frames == 0:
            s = State(*(x.detach() for x in (s.turn, s.centre, s.speed, s.spin, s.awake)))
            memory, push, twist = memory.detach(), push.detach(), twist.detach()
        on = s.awake > 0
        measure_now = torch.from_numpy(c.measured[t]) & on
        Rm = measured_pose[t, :, :3, :3]
        cm = (Rm @ com[..., None])[..., 0] + measured_pose[t, :, :3, 3]
        m = measure_now[:, None].double()
        played_turn = s.turn.detach()
        relative = torch.where(measure_now[:, None, None], Rm @ played_turn.transpose(-1, -2), eye)
        dx_m, dth_m = (cm - s.centre) * m, turn_vector(relative) * m
        near_turn = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) + 1) / 4)[:, None]
        Rt = s.turn.transpose(-1, -2)
        body = lambda x: (Rt @ x[..., None])[..., 0].float()
        since = (t - last).float()[:, None]
        turned = (played_turn.transpose(-1, -2) @ relative @ played_turn - eye).flatten(1).float()
        measure = torch.cat([body(dx_m) / 0.05, turned, m.float(), torch.from_numpy(c.gaps[t]).float()[:, None] * 100, since.log1p()], -1)
        local = (Rt[:, None] @ (f64(c.points[t]) - s.centre[:, None])[..., None])[..., 0]
        (dx, dth, dv, dw, a, al), trust, memory = look(local.float(), torch.from_numpy(c.real[t]), torch.from_numpy(seen[t]) & on,
                                                       body(s.speed), body(s.spin), measure.detach(), memory)
        world = lambda x: (s.turn @ x.double()[..., None])[..., 0] * on[:, None]
        trust_pose, trust_speed = trust[:, :1].double() * m, trust[:, 1:].double() * m
        doubt = (1 - trust_pose) * near_turn * m
        base = torch.where(measure_now[:, None, None], Rm, s.turn)
        turn = turn_matrix(world(dth)) @ turn_matrix(-doubt * dth_m) @ base
        s = State(turn, s.centre + trust_pose * dx_m + world(dx), s.speed + trust_speed * dx_m * mj.fps + world(dv),
                  s.spin + trust_speed * near_turn * dth_m * mj.fps + world(dw), s.awake)
        last = torch.where(measure_now, float(t), last)
        push, twist = world(a), world(al)
        poses[t, :, :3, :3] = s.turn.detach()
        poses[t, :, :3, 3] = (s.centre - (s.turn @ com[..., None])[..., 0]).detach()
        poses[t, :, 3, 3] = 1
        if anchor is not None and on.any():
            arm = (s.turn[:, None] @ (surface - com[:, None])[..., None])[..., 0]
            true_arm = (true[t, :, None, :3, :3] @ (surface - com[:, None])[..., None])[..., 0]
            moving = s.speed[:, None] + torch.linalg.cross(s.spin[:, None].expand_as(arm), arm)
            truly_moving = true_speed[t][:, None] + torch.linalg.cross(true_spin[t][:, None].expand_as(true_arm), true_arm)
            chunk = chunk + speed_weight * metric_like((moving - truly_moving).norm(dim=-1) / mj.fps, near).mean(-1)[on].sum() / count
            R = s.turn[of_t]
            said = (R @ anchored[..., None])[..., 0] + s.centre[of_t] - (R @ com_of[..., None])[..., 0]
            scored = on[of_t] & torch.from_numpy(asked_t != t)
            truly = (true[t, of_t, :3, :3] @ truly_anchored[..., None])[..., 0] + true[t, of_t, :3, 3]
            gap = (said - truly).norm(dim=-1)
            each = metric_like(gap, near) * scored / tracked
            chunk = chunk + each.sum()
            hidden_for, each = (t - last)[of_t], each.detach()
            parts += [float(each[hidden_for == 0].sum()), float(each[(hidden_for > 0) & (hidden_for < chunk_frames)].sum()),
                      float(each[hidden_for >= chunk_frames].sum())]
        if (t % chunk_frames == chunk_frames - 1 or t == T - 1) and torch.is_tensor(chunk):
            if learn:
                chunk.backward()
            total, chunk = total + float(chunk), 0.0
    poses = poses.numpy()
    for k in range(B):
        if first[k] > 0:
            poses[:first[k], k] = poses[first[k], k]
    return total, poses, parts


def metric_like(gap, near):
    return gap / (gap + near) if near else gap


def surface_error(c: Prepared, poses):
    true = c.mj.pose[:len(poses), c.mj.drawn]
    errors = []
    for k in range(len(c.first)):
        if c.first[k] < 0:
            continue
        said = np.einsum("tij,nj->tni", poses[c.first[k]:, k, :3, :3], c.surface[k]) + poses[c.first[k]:, None, k, :3, 3]
        truly = np.einsum("tij,nj->tni", true[c.first[k]:, k, :3, :3], c.surface[k]) + true[c.first[k]:, None, k, :3, 3]
        errors.append(np.linalg.norm(said - truly, axis=-1).mean(-1))
    return float(np.concatenate(errors).mean())


def wrong_turns(c: Prepared, poses):
    true = c.mj.pose[:len(poses), c.mj.drawn]
    R = np.einsum("tkij,tkjl->tkil", poses[:, :, :3, :3], true[:, :, :3, :3].transpose(0, 1, 3, 2))
    deg = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    live = np.arange(len(true))[:, None] >= np.where(c.first < 0, len(true), c.first)[None]
    return {int(k): int((deg[:, k] > WRONG_TURN_DEG)[live[:, k]].sum()) for k in range(len(c.first)) if c.first[k] >= 0}


def scored(c: Prepared, poses):
    pred = tracks(c.clip, c.truth, c.mj, poses)
    return dict(score=median_scaled(pred, c.truth), scale1=at_scale_one(pred, c.truth), surface=surface_error(c, poses), wrong=wrong_turns(c, poses))


def train_loss(look, c, chunk, speed_weight, near, learn):
    with torch.no_grad():
        anchor = unrolled(look, c, False, chunk, 0.0, 0.0)[1]
    loss, _, parts = unrolled(look, c, learn, chunk, speed_weight, near, anchor)
    return loss, parts


def validate(look, val):
    with torch.no_grad():
        return {c.clip.name: scored(c, unrolled(look, c, False, 8, 0.0, 0.0)[1]) for c in val}


def report(step, loss, said, baseline, tapip3d):
    rows, pairs = {}, {}
    for kind in ("score", "scale1"):
        look = {n: d[kind] for n, d in said.items()}
        fp = {n: d[kind] for n, d in baseline.items()}
        rows[f"look, {kind}"] = summary(list(look.values()))
        rows[f"fit and play with appearance, {kind}"] = summary(list(fp.values()))
        if tapip3d:
            rows[f"tapip3d (true depth), {kind}"] = summary([json.loads((tapip3d / f"{n}.json").read_text())["tapip3d" if kind == "score" else "tapip3d_scale1"]
                                                             for n in look])
        pairs[f"look minus fit and play, {kind}"] = paired(look, fp)
    print(f"step {step}  train loss {loss:.4f}  val surface error look {np.mean([d['surface'] for d in said.values()]):.4f} m, fit and play "
          f"{np.mean([d['surface'] for d in baseline.values()]):.4f} m\n" + table(rows) + "\n" + gaps(pairs), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    p.add_argument("--gso", type=Path, required=True)
    p.add_argument("--depth", required=True)
    p.add_argument("--raw-depth", action="store_true")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--val-every", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--speed-weight", type=float, required=True)
    p.add_argument("--near", type=float, required=True)
    p.add_argument("--tapip3d", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    names = sorted(set(args.train) | set(args.val))
    with ProcessPoolExecutor(args.workers) as pool:
        ready = dict(zip(names, pool.map(partial(prepare, args), [args.clips / n for n in names])))
    torch.set_num_threads(4)
    train, val = [ready[n] for n in args.train], [ready[n] for n in args.val]
    baseline = {c.clip.name: scored(c, c.measured_pose) for c in val}
    for c in val:
        print(c.clip.name, "wrong-turn frames per body: fit and play, depth points only", wrong_turns(c, c.plain_poses),
              "with appearance", baseline[c.clip.name]["wrong"], flush=True)
    look = Look()
    optimiser = torch.optim.Adam(look.parameters(), lr=args.lr)
    order = np.random.default_rng(0).integers(len(train), size=args.steps)
    log = dict(args={k: str(v) for k, v in vars(args).items()}, fit_and_play=baseline, evals=[])
    losses = []
    for step in range(args.steps + 1):
        if step % args.val_every == 0:
            with torch.no_grad():
                split = np.mean([train_loss(look, c, args.chunk, args.speed_weight, args.near, False)[1] for c in train], 0)
            print(f"step {step}  train track loss now {split.sum():.4f}: seen {split[0]:.4f}, hidden under {args.chunk} frames {split[1]:.4f}, "
                  f"later {split[2]:.4f}", flush=True)
            said = validate(look, val)
            report(step, float(np.mean(losses)) if losses else float("nan"), said, baseline, args.tapip3d)
            log["evals"].append(dict(step=step, loss=float(np.mean(losses)) if losses else None, clips=said))
            (args.out / "log.json").write_text(json.dumps(log))
            torch.save(look.state_dict(), args.out / "look.pt")
            losses = []
        if step == args.steps:
            break
        started = time.time()
        optimiser.zero_grad()
        c = train[order[step]]
        loss, _ = train_loss(look, c, args.chunk, args.speed_weight, args.near, True)
        torch.nn.utils.clip_grad_norm_(look.parameters(), CLIP_GRAD)
        optimiser.step()
        losses.append(loss)
        if step % 10 == 0:
            print(f"step {step} {c.clip.name} loss {loss:.4f} m {time.time() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
