# stage 1: Pi4's flow fixes each body's pose with math, constant speed when too few points
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4

from genpoint3d.data.clips import keep_settings, split, stream
from genpoint3d.evaluate.score import score, transform
from genpoint3d.external.pi4.score_on_harness import padded, pi4_size, pi4_tracks
from genpoint3d.week14.train.tools.kabsch import kabsch

MIN_POINTS = 16
STRIDE = 2
VISIBLE = 0.5
DEPTH_SLACK = 1.03
REFERENCES = ("t1", "anchor", "shape")
ICP_STEPS = 10
OUTLIER = 3.0
DRIFT_FRAMES = (1, 6, 12, 23)


def lift(xy, t, clip):
    z = clip.depth[t, xy[:, 1].astype(int), xy[:, 0].astype(int)]
    cam = np.concatenate([xy + 0.5, np.ones((len(xy), 1))], 1) @ np.linalg.inv(clip.intrinsics).T * z[:, None]
    return transform(cam, np.linalg.inv(clip.world_to_cam[t])), np.isfinite(z) & (z > 0)


def move(src, dst):
    R, ms, md, _ = kabsch(torch.ones(1, len(src), dtype=torch.float64), torch.from_numpy(src)[None], torch.from_numpy(dst)[None])
    out = np.eye(4)
    out[:3, :3] = R[0].numpy()
    out[:3, 3] = md[0].numpy() - out[:3, :3] @ ms[0].numpy()
    return out


def matches(body, a, t, flow, seen, labels, clip, scale):
    H, W = flow.shape[:2]
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE].reshape(2, -1)
    src = np.stack([u, v], 1) * scale
    cell = lambda xy: (xy * np.array(labels.shape[1:][::-1]) / np.array(clip.frames.shape[1:3][::-1])).astype(int)
    on = labels[a][tuple(cell(src).T[::-1])] == body
    dst = (flow[v, u] + 0.5) * scale - 0.5
    inside = (dst >= 0).all(1) & (dst < np.array(clip.frames.shape[1:3][::-1]) - 1).all(1)
    dst = np.where(inside[:, None], dst, 0)
    keep = on & inside & (seen[v, u] >= VISIBLE) & (labels[t][tuple(cell(dst).T[::-1])] == body)
    a_world, a_ok = lift(src[keep], a, clip)
    t_world, t_ok = lift(dst[keep], t, clip)
    ok = a_ok & t_ok
    return a_world[ok], t_world[ok]


def observed(body, t, labels, clip):
    H, W = clip.frames.shape[1:3]
    v, u = np.mgrid[0:H:2 * STRIDE, 0:W:2 * STRIDE].reshape(2, -1)
    on = labels[t][(v * labels.shape[1] // H, u * labels.shape[2] // W)] == body
    points, ok = lift(np.stack([u[on], v[on]], 1).astype(np.float64), t, clip)
    return points[ok]


def fitted_to_shape(shape, seen, guess, src, dst):
    pose = guess
    for _ in range(ICP_STEPS):
        distance, nearest = torch.cdist(torch.from_numpy(seen), torch.from_numpy(transform(shape, pose))).min(1)
        close = (distance <= OUTLIER * distance.median().clamp_min(1e-3)).numpy()
        pose = move(np.concatenate([shape[nearest.numpy()[close]], src]), np.concatenate([seen[close], dst]))
    return pose


def body_poses(body, anchor, T, reference, flows, labels, clip, scale, shape):
    poses = {anchor: np.eye(4)}
    step = np.eye(4)
    for t in range(anchor + 1, T):
        a, base = (t - 1, poses[t - 1]) if reference == "t1" else (anchor, np.eye(4))
        src, dst = matches(body, a, t, *flows[(a, t)], labels, clip, scale)
        guess = move(src, dst) @ base if len(src) >= MIN_POINTS else step @ poses[t - 1]
        if reference == "shape" and shape is not None:
            seen = observed(body, t, labels, clip)
            if len(seen) >= MIN_POINTS:
                guess = fitted_to_shape(shape, seen, guess, src, dst)
        poses[t] = guess
        step = poses[t] @ np.linalg.inv(poses[t - 1])
    return np.stack([poses.get(t, np.eye(4)) for t in range(T)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--max-size", type=int, default=384)
    args = p.parse_args()
    model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    for r in REFERENCES:
        (args.out / r).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"stage 1: Pi4 (released) flow at max side {args.max_size}, true depth and camera, true masks; "
                            f"each body's pose by Kabsch on flow matches from t-1 (t1) or from its first-seen frame (anchor), or the anchor matches "
                            f"plus ICP of the seen depth points to the body's true surface (shape), "
                            f"constant speed under {MIN_POINTS} matches; tracking mode")
    for clip, truth in stream(split(args.data, "val")[: args.clips], "true", "tracking"):
        labels = np.load(args.cache / f"{clip.name}.labels.npy")
        surface = np.load(args.cache / f"{clip.name}.surface.npy").astype(np.float64)
        true_poses = np.linalg.inv(clip.world_to_cam[0]) @ np.load(args.cache / f"{clip.name}.poses.npy").astype(np.float64)
        T = len(clip.frames)
        H0, W0 = clip.frames.shape[1:3]
        W, H = pi4_size(H0, W0, args.max_size)
        video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in clip.frames])
        images = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()
        body = truth.segment[truth.points]
        bodies = np.unique(body)
        anchors = {b: int(clip.query_t[body == b].min()) for b in bodies}
        wanted = set(range(T - 1)) | set(anchors.values())
        saved = args.out / "flows" / f"{clip.name}.npz"
        if not saved.exists():
            flows = {}
            for a, _, tracks_2d, _, visibility in pi4_tracks(model, images, sorted(wanted)):
                dense = tracks_2d[0].float().cpu().numpy()
                seen = visibility[0].float().cpu().numpy()
                for t in range(a + 1, T):
                    if t == a + 1 or a in anchors.values():
                        flows[f"{a}_{t}"] = np.stack([dense[t, ..., 0], dense[t, ..., 1], seen[t]]).astype(np.float16)
            saved.parent.mkdir(exist_ok=True)
            np.savez(saved, **flows)
        flows = {tuple(map(int, k.split("_"))): (v[:2].transpose(1, 2, 0).astype(np.float32), v[2].astype(np.float32)) for k, v in np.load(saved).items()}
        scale = W0 / W
        starts = transform(clip.query_xyz, np.linalg.inv(clip.world_to_cam[0]))
        for r in REFERENCES:
            shapes = {b: transform(surface[b - 1], true_poses[b - 1, anchors[b]]) if b > 0 else None for b in bodies}
            poses = {b: body_poses(b, anchors[b], T, r, flows, labels, clip, scale, shapes[b]) for b in bodies}
            world = np.empty((T, len(body), 3))
            for b in bodies:
                n = body == b
                back = np.linalg.inv(poses[b][clip.query_t[n]])
                local = np.einsum("nij,nj->ni", back[:, :3, :3], starts[n]) + back[:, :3, 3]
                world[:, n] = np.einsum("tij,nj->tni", poses[b][:, :3, :3], local) + poses[b][:, None, :3, 3]
            cam = np.einsum("tij,tnj->tni", clip.world_to_cam[:T, :3, :3], world) + clip.world_to_cam[:T, None, :3, 3]
            xy = cam[..., :2] / cam[..., 2:] * clip.intrinsics[[0, 1], [0, 1]] + clip.intrinsics[:2, 2]
            inside = (cam[..., 2] > 0) & (xy >= 0).all(-1) & (xy < [W0, H0]).all(-1)
            px = np.where(inside[..., None], xy, 0).astype(int)
            depth = clip.depth[np.arange(T)[:, None], px[..., 1], px[..., 0]]
            visible = inside & (cam[..., 2] <= depth * DEPTH_SLACK)
            first = transform(world, clip.world_to_cam[0])
            pred, vis = padded(first, visible, clip.length)
            s = score(pred, vis, clip.world_to_cam, truth, "true", False)
            s["drift"] = drift(poses, anchors, true_poses, surface)
            np.savez(args.out / r / f"{clip.name}.npz", tracks=pred, visible=vis, poses=np.stack([poses[b] for b in bodies]), bodies=bodies)
            (args.out / r / f"{clip.name}.json").write_text(json.dumps(s))
            print(clip.name, r, {k: v for k, v in s.items() if not k.endswith("_n")}, flush=True)


def drift(poses, anchors, true_poses, surface):
    out = {"still": {t: [] for t in DRIFT_FRAMES}, "moving": {t: [] for t in DRIFT_FRAMES}}
    for b, pose in poses.items():
        if b == 0:
            continue
        path = true_poses[b - 1, :, :3, 3]
        kind = "still" if np.linalg.norm(path - path[anchors[b]], axis=-1).max() < 0.01 else "moving"
        radius = np.linalg.norm(surface[b - 1], axis=-1).max()
        for t in DRIFT_FRAMES:
            if anchors[b] < t < len(pose):
                out[kind][t].append(np.linalg.norm(transform(path[anchors[b]][None], pose[t])[0] - path[t]) / radius)
    return {k: {t: round(float(np.mean(e)), 3) if e else None for t, e in v.items()} for k, v in out.items()}


if __name__ == "__main__":
    main()
