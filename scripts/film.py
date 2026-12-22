import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BLUR_STEPS = 24


def pose_at(poses, t):
    low = int(np.clip(np.floor(t), 0, len(poses) - 2))
    share = float(np.clip(t - low, 0, 1))
    turn = Slerp([0, 1], Rotation.from_matrix(poses[low:low + 2, :3, :3]))(share).as_matrix()
    return turn, (1 - share) * poses[low, :3, 3] + share * poses[low + 1, :3, 3]


def flows(scene, depth, seg, t):
    H, W = depth.shape
    focal = W / 2 / np.tan(np.radians(float(scene["fov"])) / 2)
    v, u = np.mgrid[:H, :W] + 0.5
    rays = np.stack([(u - W / 2) / focal, (v - H / 2) / focal, np.ones_like(u)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    world = scene["eye"][t] + (rays * depth[..., None]) @ scene["rot"][t]
    out = []
    for k, offset in enumerate(scene["sub_offsets"]):
        moved = world.copy()
        for s in np.unique(seg):
            if s == 0 or s > scene["poses"].shape[1]:
                continue
            mask = seg == s
            r0, p0 = scene["poses"][t, s - 1, :3, :3], scene["poses"][t, s - 1, :3, 3]
            r1, p1 = pose_at(scene["poses"][:, s - 1], t + offset)
            moved[mask] = (world[mask] - p0) @ r0 @ r1.T + p1
        cam = (moved - scene["eye_sub"][t, k]) @ scene["rot_sub"][t, k].T
        z = np.maximum(cam[..., 2], 1e-6)
        out.append(np.stack([focal * cam[..., 0] / z + W / 2 - u, focal * cam[..., 1] / z + H / 2 - v], -1))
    return out


def spread(values, known):
    label = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    source = np.zeros(label.max() + 1, int)
    source[label[known]] = np.flatnonzero(known)
    return values.reshape(known.size, -1)[source[label]].reshape(values.shape)


def beside_moving(knots, background):
    travel = knots[-1] - knots[0]
    moving = np.linalg.norm(travel - spread(travel, background), axis=-1) > 1
    return cv2.dilate(moving.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def inside(mask):
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return inner if inner.any() else mask


def around(mask, knots):
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    reach = int(np.ceil(max(np.abs(f[mask]).max() for f in knots))) + 8
    return np.s_[max(rows[0] - reach, 0):rows[-1] + reach + 1, max(columns[0] - reach, 0):columns[-1] + reach + 1]


def layers_of(image, depth, seg, knots):
    moving = beside_moving(knots, inside(seg == 0))
    layers = []
    for s in np.unique(seg):
        box = around(seg == s, knots) if s else np.s_[:, :]
        mask, beside, picture = (seg == s)[box], moving[box], image[box]
        known = inside(mask)
        kept = mask & (known | ~beside)
        colour = np.where(kept[..., None], picture, cv2.GaussianBlur(spread(picture, known), (0, 0), 1.5))
        flow = [np.where(mask[..., None], f[box], cv2.GaussianBlur(spread(f[box], known), (0, 0), 5)) for f in knots]
        cover = mask.astype(np.float32)
        cover = np.where(beside, cv2.GaussianBlur(cover, (0, 0), 0.8), cover)
        layers.append((s, np.median(depth[box][mask]), box, cover, colour, spread(depth[box], known), flow))
    return sorted(layers, key=lambda layer: (layer[0] != 0, -layer[1]))


def motion_blurred(image, depth, seg, knots, offsets):
    H, W = depth.shape
    layers = layers_of(image, depth, seg, knots)
    total = np.zeros_like(image)
    for offset in np.linspace(offsets[0], offsets[-1], BLUR_STEPS):
        k = int(np.clip(np.searchsorted(offsets, offset) - 1, 0, len(offsets) - 2))
        share = np.float32((offset - offsets[k]) / (offsets[k + 1] - offsets[k]))
        shown, front = image.copy(), np.full((H, W), np.inf, np.float32)
        for s, _, box, mask, colour, far, flow in layers:
            step = (1 - share) * flow[k] + share * flow[k + 1]
            v, u = np.mgrid[:mask.shape[0], :mask.shape[1]].astype(np.float32)
            x, y = u - step[..., 0], v - step[..., 1]
            tint = cv2.remap(colour, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cover = cv2.remap(mask, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            distance = cv2.remap(far, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            if s == 0:
                shown, front = tint, np.where(cover > 0.5, distance, np.float32(np.inf))
                continue
            seen = cover * (distance < front[box])
            shown[box] += seen[..., None] * (tint - shown[box])
            front[box] = np.where(seen > 0.5, distance, front[box])
        total += shown
    return total / BLUR_STEPS


def filmed(folder):
    started = time.time()
    scene = dict(np.load(folder / "scene.npz"))
    render = np.load(folder / "render.npz")
    clean = folder / "frames_clean"
    for t, (depth, seg) in enumerate(zip(render["depth"].astype(np.float32), render["seg"])):
        image = (cv2.imread(str(clean / f"{t:03d}.png")).astype(np.float32) / 255) ** 2.2
        knots = [flow.astype(np.float32) for flow in flows(scene, depth, seg, t)]
        blurred = motion_blurred(image, depth, seg, knots, scene["sub_offsets"])
        cv2.imwrite(str(folder / "frames" / f"{t:03d}.png"), np.round(np.clip(blurred, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["film"] = dict(motion_blur_shutter_frames=float(scene["shutter"]), motion_blur_steps=BLUR_STEPS, seconds=time.time() - started)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    (folder / "film.done").touch()
    print(f"{folder.name}: motion blur, shutter {float(scene['shutter']):.2f} frame, in {time.time() - started:.1f} s", flush=True)


def reprojection_check(folder):
    scene = np.load(folder / "scene.npz")
    render = np.load(folder / "render.npz")
    clean = folder / "frames_clean"
    T, H, W = render["depth"].shape
    v, u = np.mgrid[:H, :W].astype(np.float32)
    k = len(scene["sub_offsets"]) // 2
    gaps = []
    for t in range(T - 1):
        moved = dict(scene)
        moved["sub_offsets"] = np.array([1.0])
        moved["eye_sub"], moved["rot_sub"] = scene["eye_sub"][:, k:k + 1].copy(), scene["rot_sub"][:, k:k + 1].copy()
        moved["eye_sub"][t, 0], moved["rot_sub"][t, 0] = scene["eye"][t + 1], scene["rot"][t + 1]
        flow = flows(moved, render["depth"][t], render["seg"][t], t)[0]
        now = cv2.imread(str(clean / f"{t:03d}.png")).astype(np.float32)
        nxt = cv2.imread(str(clean / f"{t + 1:03d}.png")).astype(np.float32)
        warped = cv2.remap(nxt, u + flow[..., 0].astype(np.float32), v + flow[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        gaps.append((np.median(np.abs(warped - now)), np.median(np.abs(nxt - now)), np.median(np.linalg.norm(flow, axis=-1))))
    gaps = np.array(gaps)
    print(f"{folder.name}: next frame warped by our flow differs {gaps[:, 0].mean():.2f} grey levels, unwarped {gaps[:, 1].mean():.2f}; median flow {gaps[:, 2].mean():.1f} px")


for clip_folder in sys.argv[1:]:
    if clip_folder == "--check":
        continue
    (reprojection_check if "--check" in sys.argv else filmed)(Path(clip_folder))
