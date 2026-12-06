import argparse
import glob
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from genpoint3d.harness.clips import adt
from genpoint3d.harness.score import median_scale, score, summary, table, to_first_camera, transform

SIZE = 512
MIN_SEEN = 10
SIGMA_PX = 2.0
DEPTH_ERROR = 0.03
BODY_DEPTH_ERROR = 0.3
FRAME_SCALE_SPREAD = 0.1
MIN_BODY = 4
DOSES = [("clean", 0), ("camera_turn_deg", 0.5), ("camera_turn_deg", 1.0), ("camera_turn_deg", 2.0), ("camera_shift_m", 0.01),
         ("camera_shift_m", 0.03), ("depth_scale", 0.02), ("depth_scale", 0.05), ("point_noise_m", 0.01), ("point_noise_m", 0.02),
         ("point_noise_m", 0.05)]


def kabsch(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, md - R @ ms


def pixels(cam, fx, fy, cx, cy):
    z = np.where(np.abs(cam[..., 2]) > 1e-6, cam[..., 2], 1e-6)
    return fx * cam[..., 0] / z + cx, fy * cam[..., 1] / z + cy


def lift(u, v, depth, fx, fy, cx, cy):
    ui, vi = np.clip(np.round(u).astype(int), 0, SIZE - 1), np.clip(np.round(v).astype(int), 0, SIZE - 1)
    d = np.stack([depth[t][vi[t], ui[t]] for t in range(len(u))]).astype(np.float64)
    return np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)


def needles(cam, seen, c2w, fx, fy, cx, cy, rounds=4):
    T, N = seen.shape
    u, v = pixels(cam, fx, fy, cx, cy)
    ray = np.einsum("tij,tnj->tni", c2w[:, :3, :3], np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1))
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    p = transform(cam, c2w)
    z = np.clip(np.abs(cam[..., 2]), 0.05, None)
    s_perp, s_ray = z * SIGMA_PX / fx, DEPTH_ERROR * z
    across = np.eye(3) - ray[..., :, None] * ray[..., None, :]
    along = ray[..., :, None] * ray[..., None, :]
    X = np.full((N, 3), np.nan)
    w_ray = np.ones((T, N))
    ok = seen.sum(0) >= 2
    for _ in range(rounds):
        J = across / s_perp[..., None, None] ** 2 + w_ray[..., None, None] * along / s_ray[..., None, None] ** 2
        J = np.where(seen[..., None, None], J, 0)
        A, b = J.sum(0), np.einsum("tnij,tnj->ni", J, np.where(seen[..., None], p, 0))
        X[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        w_ray = 1 / (1 + (np.einsum("tni,tni->tn", X[None] - p, ray) / s_ray) ** 2)
    ux, vx = pixels(transform(np.broadcast_to(X, (T, N, 3)), np.linalg.inv(c2w)), fx, fy, cx, cy)
    err = np.hypot(ux - u, vx - v)
    reproj = np.array([np.median(err[seen[:, n], n]) if ok[n] else np.inf for n in range(N)])
    return X, reproj


def still_points(cam, seen, c2w, fx, fy, cx, cy):
    X, reproj = needles(cam, seen, c2w, fx, fy, cx, cy)
    return (reproj < 3 * SIGMA_PX) & (seen.sum(0) >= MIN_SEEN), X


def mates_of(world, seen, depth, moving):
    idx = np.nonzero(moving)[0]
    mates = np.zeros((len(idx), len(idx)), bool)
    for a, i in enumerate(idx):
        both = seen[:, i:i + 1] & seen[:, idx]
        gap = np.linalg.norm(world[:, idx] - world[:, i:i + 1], axis=-1)
        count = both.sum(0)
        mean = np.where(both, gap, 0).sum(0) / np.maximum(count, 1)
        std = np.sqrt(np.where(both, (gap - mean) ** 2, 0).sum(0) / np.maximum(count, 1))
        mates[a] = (count >= MIN_SEEN) & (std < 0.02 + 0.02 * depth[i])
        mates[a, a] = False
    return idx, mates


def bodies_of(idx, mates):
    if not len(idx):
        return []
    _, label = connected_components(sparse.csr_matrix(mates | mates.T), directed=False)
    return [idx[label == k] for k in np.unique(label) if (label == k).sum() >= MIN_BODY]


def body_poses(world, seen, Y, known):
    A, ok = np.tile(np.eye(4), (len(world), 1, 1)), np.zeros(len(world), bool)
    for t in range(len(world)):
        m = seen[t] & known
        if m.sum() >= MIN_BODY:
            A[t, :3, :3], A[t, :3, 3] = kabsch(Y[m], world[t, m])
            ok[t] = True
    return A, ok


def pose_to_pixels(B, Y, u, v, d, fx, fy, cx, cy):
    def resid(p):
        Xc = Y @ Rotation.from_rotvec(p[:3]).as_matrix().T + p[3:]
        z = np.clip(Xc[:, 2], 1e-3, None)
        return np.concatenate([(fx * Xc[:, 0] / z + cx - u) / SIGMA_PX, (fy * Xc[:, 1] / z + cy - v) / SIGMA_PX, (z - d) / (0.1 * d)])
    p = least_squares(resid, np.concatenate([Rotation.from_matrix(B[:3, :3]).as_rotvec(), B[:3, 3]]), loss="cauchy", f_scale=3.0, max_nfev=50).x
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = Rotation.from_rotvec(p[:3]).as_matrix(), p[3:]
    return out


def first_fit(cam, seen, c2w, w2c, intrinsics):
    world = transform(cam, c2w)
    u, v = pixels(cam, *intrinsics)
    r = seen.sum(1).argmax()
    Y, known = world[r].copy(), seen[r].copy()
    for round_no in range(3):
        A, ok = body_poses(world, seen, Y, known)
        for t in np.nonzero(ok)[0] if round_no else ():
            m = seen[t] & known
            A[t] = c2w[t] @ pose_to_pixels(w2c[t] @ A[t], Y[m], u[t, m], v[t, m], np.clip(cam[t, m, 2], 0.05, None), *intrinsics)
        use = seen & ok[:, None]
        X, reproj = needles(cam, use, np.linalg.inv(A) @ c2w, *intrinsics)
        known = (reproj < 3 * SIGMA_PX) & (use.sum(0) >= MIN_SEEN)
        Y = np.where(known[:, None], X, Y)
    return A, ok, X, use


def joint_fit(A, ok, Y0, use, cam, c2w, w2c, fx, fy, cx, cy):
    F = np.nonzero(ok)[0]
    pts = np.nonzero((use[F].sum(0) >= 2) & np.isfinite(Y0).all(1))[0]
    B = w2c[F] @ A[F]
    fi, pi = np.nonzero(use[F][:, pts])
    u, v = pixels(cam[F[fi], pts[pi]], fx, fy, cx, cy)
    d = np.clip(cam[F[fi], pts[pi], 2], 0.05, None)
    nF, nP, nO = len(F), len(pts), len(fi)
    x0 = np.concatenate([Rotation.from_matrix(B[:, :3, :3]).as_rotvec().ravel(), B[:, :3, 3].ravel(), np.zeros(nF), Y0[pts].ravel()])

    def unpack(x):
        return x[:3 * nF].reshape(nF, 3), x[3 * nF:6 * nF].reshape(nF, 3), x[6 * nF:7 * nF], x[7 * nF:].reshape(nP, 3)

    def resid(x):
        rv, tr, log_scale, Yp = unpack(x)
        Xc = np.einsum("kij,kj->ki", Rotation.from_rotvec(rv).as_matrix()[fi], Yp[pi]) + tr[fi]
        z = np.clip(Xc[:, 2], 1e-3, None)
        return np.concatenate([(fx * Xc[:, 0] / z + cx - u) / SIGMA_PX, (fy * Xc[:, 1] / z + cy - v) / SIGMA_PX,
                               (Xc[:, 2] - np.exp(log_scale[fi]) * d) / (BODY_DEPTH_ERROR * d), log_scale / FRAME_SCALE_SPREAD])

    cols = np.concatenate([3 * fi[:, None] + np.arange(3), 3 * nF + 3 * fi[:, None] + np.arange(3), 6 * nF + fi[:, None], 7 * nF + 3 * pi[:, None] + np.arange(3)], 1)
    rows = np.concatenate([np.repeat(np.arange(nO) + b * nO, 10) for b in range(3)] + [3 * nO + np.arange(nF)])
    S = sparse.coo_matrix((np.ones(len(rows)), (rows, np.concatenate([cols.ravel()] * 3 + [6 * nF + np.arange(nF)]))), shape=(3 * nO + nF, len(x0)))
    rv, tr, _, Yp = unpack(least_squares(resid, x0, jac_sparsity=S.tocsr(), loss="cauchy", f_scale=3.0, x_scale="jac", tr_solver="lsmr", max_nfev=100).x)
    Bn = np.tile(np.eye(4), (nF, 1, 1))
    Bn[:, :3, :3], Bn[:, :3, 3] = Rotation.from_rotvec(rv).as_matrix(), tr
    A = A.copy()
    A[F] = c2w[F] @ Bn
    Y = np.full_like(Y0, np.nan)
    Y[pts] = Yp
    return A, Y


def fit_body(cam, seen, c2w, w2c, intrinsics):
    A, ok, Y0, use = first_fit(cam, seen, c2w, w2c, intrinsics)
    if not use.any():
        return None
    A, Y = joint_fit(A, ok, Y0, use, cam, c2w, w2c, *intrinsics)
    placed = np.einsum("tij,nj->tni", A[:, :3, :3], np.nan_to_num(Y)) + A[:, None, :3, 3]
    u, v = pixels(cam, *intrinsics)
    ux, vx = pixels(transform(placed, w2c), *intrinsics)
    err = np.hypot(ux - u, vx - v)
    reproj = np.array([np.median(err[use[:, n], n]) if use[:, n].any() else np.inf for n in range(cam.shape[1])])
    return placed, ok, (reproj < 3 * SIGMA_PX) & (use.sum(0) >= MIN_SEEN) & np.isfinite(Y).all(1)


def between(path, seen_at, t):
    before, after = seen_at[seen_at < t], seen_at[seen_at > t]
    if len(before) and len(after):
        a, b = before[-1], after[0]
        return path[a] + (path[b] - path[a]) * (t - a) / (b - a)
    return path[before[-1] if len(before) else after[0]]


def body_world(pred_cam, seen, c2w, w2c, intrinsics, hold_unknown):
    world = transform(pred_cam, c2w)
    depth = np.array([np.median(np.abs(pred_cam[seen[:, n], n, 2])) if seen[:, n].any() else 1.0 for n in range(pred_cam.shape[1])])
    still, place = still_points(pred_cam, seen, c2w, *intrinsics)
    out = world.copy()
    out[:, still] = place[still][None]
    if hold_unknown:
        for n in np.nonzero(~still & seen.any(0))[0]:
            seen_n = np.nonzero(seen[:, n])[0]
            for t in np.nonzero(~seen[:, n])[0]:
                out[t, n] = between(world[:, n], seen_n, t)
    idx, mates = mates_of(world, seen, depth, ~still & (seen.sum(0) >= MIN_SEEN))
    for a, n in enumerate(idx):
        group = idx[mates[a]]
        seen_n = np.nonzero(seen[:, n])[0]
        for t in np.nonzero(~seen[:, n])[0]:
            ref = seen_n[np.abs(seen_n - t).argmin()]
            both = group[seen[ref, group] & seen[t, group]]
            if len(both) >= 3:
                R, tr = kabsch(world[ref, both], world[t, both])
                out[t, n] = R @ world[ref, n] + tr
            elif hold_unknown:
                out[t, n] = between(world[:, n], seen_n, t)
    for body in bodies_of(idx, mates):
        fitted = fit_body(pred_cam[:, body], seen[:, body], c2w, w2c, intrinsics)
        if fitted is not None:
            placed, ok, good = fitted
            out[np.ix_(ok, body[good])] = placed[np.ix_(ok, good)]
    return transform(out, w2c), still


def hold_only(cam, seen, c2w, w2c):
    world = transform(cam, c2w)
    out = world.copy()
    for n in np.nonzero(seen.any(0))[0]:
        seen_n = np.nonzero(seen[:, n])[0]
        for t in np.nonzero(~seen[:, n])[0]:
            out[t, n] = between(world[:, n], seen_n, t)
    return transform(out, w2c)


def drift(rng, T, size):
    walk = np.cumsum(rng.normal(size=(T, 3)), 0)
    walk -= walk.mean(0)
    return walk * size / np.sqrt((walk ** 2).sum(1).mean())


def dosed(truth, vis, w2c, kind, size, rng):
    T = len(truth)
    seen_cam = truth.copy()
    est = w2c.copy()
    if kind == "camera_turn_deg":
        turns = drift(rng, T, np.radians(size))
        for t in range(T):
            est[t, :3, :3] = Rotation.from_rotvec(turns[t]).as_matrix() @ w2c[t, :3, :3]
            est[t, :3, 3] = Rotation.from_rotvec(turns[t]).as_matrix() @ w2c[t, :3, 3]
    if kind == "camera_shift_m":
        est[:, :3, 3] += drift(rng, T, size)
    if kind == "depth_scale":
        seen_cam = seen_cam * (1 + rng.normal(0, size, (T, 1, 1)))
    if kind == "point_noise_m":
        seen_cam = seen_cam + rng.normal(0, size, seen_cam.shape)
    return np.where(vis[..., None], seen_cam, np.nan), est


def score_clip(job, args):
    clip_no, path = job
    name = os.path.basename(path)[:-4]
    clip, known = adt(path, os.path.join(args.queries, name + ".npz"))
    truth, vis, w2c = known.tracks, known.visible, known.world_to_cam
    c2w = np.linalg.inv(w2c)
    intrinsics = tuple(clip.intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]])
    runs = {}
    for kind, size in DOSES if args.test == "doses" else ():
        seen_cam, est = dosed(truth, vis, w2c, kind, size, np.random.default_rng([clip_no, int(size * 1000)]))
        runs[f"{kind} {size:g}"] = body_world(np.nan_to_num(seen_cam), vis, np.linalg.inv(est), est, intrinsics, hold_unknown=True)[0]
        runs[f"{kind} {size:g} hold_in_world"] = hold_only(np.nan_to_num(seen_cam), vis, np.linalg.inv(est), est)
    if args.test == "tapip3d":
        depth = np.load(os.path.join(args.depth, name + ".npy"), mmap_mode="r")
        lifted = np.where(vis[..., None], lift(*pixels(truth, *intrinsics), depth, *intrinsics), 0)
        lifted = lifted * median_scale(lifted, truth, vis)
        runs["true_2d_dp2_hold_in_world"] = hold_only(lifted, vis, c2w, w2c)
        runs["true_2d_dp2_body_world"] = body_world(lifted, vis, c2w, w2c, intrinsics, hold_unknown=True)[0]
    for mode in ("camera", "world") if args.test == "tapip3d" else ():
        pr = np.load(os.path.join(args.pred, f"{name}_{mode}.npz"))
        cam = pr["tracks_XYZ"] * median_scale(pr["tracks_XYZ"], truth, vis)
        seen = pr["visibility"].astype(bool)
        runs[f"tapip3d_{mode}"] = cam
        runs[f"tapip3d_{mode}_hold_in_world"] = hold_only(cam, seen, c2w, w2c)
        runs[f"body_world_from_tapip3d_{mode}"] = body_world(cam, seen, c2w, w2c, intrinsics, hold_unknown=True)[0]
    return {run: score(to_first_camera(pred, w2c), known) for run, pred in runs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", default=os.path.expanduser("~/data/adt/clips"))
    p.add_argument("--queries", default=os.path.expanduser("~/data/adt/queries"))
    p.add_argument("--pred", default=os.path.expanduser("~/data/adt_tapip3d/pred"))
    p.add_argument("--depth", default=os.path.expanduser("~/data/adt_tapip3d/depth"))
    p.add_argument("--test", choices=["tapip3d", "doses"], default="tapip3d")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    jobs = list(enumerate(sorted(glob.glob(os.path.join(args.clips, "*.npz")))))
    with Pool(args.workers) as pool:
        per_clip = pool.map(partial(score_clip, args=args), jobs)
    print(table({run: summary([scores[run] for scores in per_clip]) for run in per_clip[0]}))


if __name__ == "__main__":
    main()
