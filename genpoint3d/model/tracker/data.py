from pathlib import Path

import numpy as np
import torch
from torch import nn

from genpoint3d.data.traj_scale import MATCH_SPREAD, RADIUS, REACH, TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import transform

SCRATCH = Path.home() / "scratch"
CACHES = {SCRATCH / "cache" / "kubric_dense_own": SCRATCH / "cache" / "kubric_frames384",
          SCRATCH / "cache" / "kubric_more_dense_own": SCRATCH / "cache" / "kubric_more_frames384"}
DEPTH = ".depth.npy"
CNN = ".cnn.npy"
STRIDE = 4
MIN_RADIUS_M = 0.25
MIN_BOX_POINTS = 2
MIN_OBJECT_POINTS = 3
JITTER = 0.1
NOISE_RADII, NOISE_DEGREES = 0.2, 20.0
SHAPE_POINTS, SHAPE_CLEAN, SHAPE_NOISE = 64, 0.5, (0.01, 1.0)


def frame_spread(first):
    first = first.float()
    mean = first.mean(dim=(2, 3))
    return mean, (first - mean[:, :, None, None]).std(dim=(1, 2, 3)).clamp_min(1e-6)


def cached(name):
    return any((cache / f"{name}.pt").exists() for cache in CACHES)


def source(name):
    found = [(cache / f"{name}.pt", frames) for cache, frames in CACHES.items() if (cache / f"{name}.pt").exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"clip {name} is in {len(found)} of the caches {list(CACHES)}")
    return found[0]


def image_projection(K, E, hw, unit):
    K = K.clone()
    K[..., 0, :] /= hw[1]
    K[..., 1, :] /= hw[0]
    A = K @ E[..., :3, :]
    return torch.cat([A[..., :3] * unit, A[..., 3:]], dim=-1)


def cell_xyz(depth, proj):
    T, h, w = depth.shape
    v = (torch.arange(h, dtype=torch.float32) + 0.125) / h
    u = (torch.arange(w, dtype=torch.float32) + 0.125) / w
    uv = torch.stack(torch.meshgrid(u, v, indexing="xy"), dim=-1).reshape(1, -1, 2)
    z = depth.flatten(1).clamp(max=RADIUS)[..., None]
    q = torch.cat([uv * z, z], dim=-1).double()
    pos = torch.einsum("tij,tnj->tni", torch.linalg.inv(proj[..., :3].double()), q - proj[:, None, :, 3].double())
    return pos.float().transpose(1, 2).reshape(T, 3, h, w)


def cell_depth(depth, res):
    H, W = depth.shape[1:3]
    j = np.arange(res // STRIDE)
    return depth[:, ((2 * STRIDE * j + 1) * H) // (2 * res)][:, :, ((2 * STRIDE * j + 1) * W) // (2 * res)].astype(np.float32)


def scene(name, frames=None, fresh=False):
    path, frames_dir = source(name)
    saved = torch.load(path, weights_only=False)
    T = frames or saved["traj_metric"].shape[0]
    depth = torch.from_numpy(np.load(frames_dir / f"{name}{DEPTH}")[:T]).float()
    K, E, hw = saved["intrinsics"][:T].float(), saved["extrinsics"][:T].float(), saved["hw"]
    unit = frame_spread(cell_xyz(depth[:1], image_projection(K[:1], E[:1], hw, 1.0)))[1][0] / MATCH_SPREAD
    proj = image_projection(K, E, hw, unit)
    p = saved["patch_xyz"][:T].float()
    return {"name": name, "saved": saved, "unit": unit, "hw": hw, "K": K, "E": E, "frames_dir": frames_dir,
            "context": saved["context"][:T].float(),
            "patch_xyz": p * (RADIUS / p.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1) / unit, "camera": proj,
            "cnn": torch.from_numpy(np.load(frames_dir / f"{name}{CNN}")[:T]), "xyz_map": cell_xyz(depth, proj),
            "focal": torch.stack([K[:, 0, 0] / hw[1], K[:, 1, 1] / hw[0]], -1)} | objects(saved, T, unit, proj, None if fresh else torch.Generator().manual_seed(0))


def objects(saved, T, unit, camera, draw):
    segment, centre, traj = saved["segment"].long(), saved["centre_metric"][:T].float(), saved["traj_metric"][:T].float()
    ids, count = segment[segment > 0].unique(return_counts=True)
    ids = ids[count >= MIN_OBJECT_POINTS]
    first = torch.stack([torch.nonzero(segment == k)[0, 0] for k in ids])
    centres = centre[:, first]
    r = torch.stack([(traj[0, segment == k] - centres[0, i]).norm(dim=-1).max() for i, k in enumerate(ids)]).clamp_min(MIN_RADIUS_M)
    boxes, boxed = tight_boxes(traj / unit, saved["visibility"][:T], segment, ids, camera)
    shape = torch.stack([(lambda own: own[torch.randint(len(own), (SHAPE_POINTS,), generator=draw)])(traj[0, segment == k] - centres[0, i]) for i, k in enumerate(ids)]) / unit
    return {"ids": ids, "centres": centres / unit, "rotations": true_rotations(traj, centres, segment, ids), "start_position": centres[0] / unit,
            "radius": r / unit, "boxes": boxes, "boxed": boxed, "shape": shape, "shape_noise": torch.zeros(len(ids))}


def true_rotations(traj, centres, segment, ids):
    rotations = []
    for i, k in enumerate(ids):
        local = traj[:, segment == k].double() - centres[:, i, None].double()
        U, _, Vh = torch.linalg.svd(torch.einsum("tni,nj->tij", local, local[0]))
        flip = torch.ones(len(local), 3, dtype=torch.float64)
        flip[:, 2] = torch.linalg.det(U @ Vh).sign()
        rotations.append((U * flip[:, None]) @ Vh)
    return torch.stack(rotations, 1).float()


def tight_boxes(points, visible, segment, ids, camera):
    on_image = torch.einsum("tij,tnj->tni", camera[..., :3], points) + camera[:, None, :, 3]
    uv = on_image[..., :2] / on_image[..., 2:]
    boxes = torch.zeros(len(visible), len(ids), 4)
    boxed = torch.zeros(len(visible), len(ids), dtype=torch.bool)
    for i, k in enumerate(ids):
        for t in range(len(visible)):
            seen = uv[t, (segment == k) & visible[t]]
            if len(seen) >= MIN_BOX_POINTS:
                boxes[t, i] = torch.cat([seen.amin(0), seen.amax(0)])
                boxed[t, i] = True
    return boxes, boxed


def axis_angle(vector):
    angle = vector.norm(dim=-1, keepdim=True)[..., None]
    k = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    zero = torch.zeros_like(k[..., 0])
    cross = torch.stack([zero, -k[..., 2], k[..., 1], k[..., 2], zero, -k[..., 0], -k[..., 1], k[..., 0], zero], -1).view(*k.shape, 3)
    return torch.eye(3) + angle.sin() * cross + (1 - angle.cos()) * cross @ cross


def noisy_shape(shape, radius):
    low, high = np.log(SHAPE_NOISE[0]), np.log(SHAPE_NOISE[1])
    noise = torch.where(torch.rand(len(shape)) < SHAPE_CLEAN, 0.0, torch.empty(len(shape)).uniform_(low, high).exp())
    return shape + torch.randn_like(shape) * (noise * radius)[:, None, None], noise


def noisy_starts(centres, rotations, radius, start_position):
    T, S = centres.shape[:2]
    position = centres + torch.randn(T, S, 3) * NOISE_RADII * radius[:, None]
    direction = nn.functional.normalize(torch.randn(T, S, 3), dim=-1)
    angle = torch.rand(T, S, 1) * np.deg2rad(NOISE_DEGREES)
    rotation = axis_angle(direction * angle) @ rotations
    rotation[0] = torch.eye(3)
    return starts_from(position, rotation, start_position)


def starts_from(position, rotation, start_position):
    still, eye = position[:1] * 0, torch.eye(3, device=position.device).expand(1, *position.shape[1:2], 3, 3)
    return {"frame_position": torch.cat([start_position[None], position[:-1]]), "frame_rotation": torch.cat([eye, rotation[:-1]]),
            "last_move": torch.cat([still, still, position[1:-1] - position[:-2]]),
            "last_turn": torch.cat([eye, eye, rotation[1:-1] @ rotation[:-2].transpose(-1, -2)])}


def near(s, anchor, query_t):
    return transform(anchor[:, None], s["E"][query_t])[:, 0].norm(dim=-1) <= REACH


def clip_inputs(s, device):
    return {k: s[k][None].to(device) for k in ("context", "patch_xyz", "cnn", "xyz_map", "camera", "focal", "start_position", "radius", "shape", "shape_noise")} | {
        "unit": s["unit"].reshape(1).to(device), "alive": torch.ones(1, len(s["radius"]), dtype=torch.bool, device=device)}


OBJECT_AXIS = {"radius": 1, "alive": 1, "shape": 1, "shape_noise": 1, "start_position": 1, "frame_position": 2, "last_move": 2, "frame_rotation": 2, "last_turn": 2}
CLIP_KEYS = ("context", "patch_xyz", "cnn", "xyz_map", "camera", "focal", "unit") + tuple(OBJECT_AXIS)


def collate(batches):
    S = max(b["radius"].shape[1] for b in batches)
    fill = {"radius": torch.tensor(1.0), "alive": torch.tensor(False), "shape_noise": torch.tensor(1.0), "frame_rotation": torch.eye(3), "last_turn": torch.eye(3)}

    def padded(k, x):
        if k not in OBJECT_AXIS:
            return x
        extra = list(x.shape)
        extra[OBJECT_AXIS[k]] = S - x.shape[OBJECT_AXIS[k]]
        return torch.cat([x, fill.get(k, torch.tensor(0.0)).to(x).expand(extra)], OBJECT_AXIS[k])
    return {k: torch.cat([padded(k, b[k]) for b in batches]) for k in CLIP_KEYS}


def point_inputs(s, anchor, query_t, query_uv, device):
    H, W = s["hw"]
    return {"anchor": (anchor / s["unit"])[None].to(device), "query_t": query_t[None].to(device),
            "uv": ((query_uv.float() + 0.5) / torch.tensor([W, H]))[None].to(device)}


def example(name, points, device, fixed=False):
    s = scene(name, fresh=True)
    saved = s["saved"]
    traj, anchor = saved["traj_metric"].float(), saved["anchor_metric"].float()
    query_t = saved["query_t"].long()
    i = torch.nonzero(near(s, anchor, query_t))[:, 0]
    i = i[torch.randperm(len(i), generator=torch.Generator().manual_seed(0) if fixed else None)[:points]]
    if not fixed:
        s["start_position"] = s["start_position"] + torch.randn_like(s["start_position"]) * JITTER * s["radius"][:, None]
        s["radius"] = s["radius"] * torch.empty_like(s["radius"]).uniform_(-JITTER, JITTER).exp()
    starts = noisy_starts(s["centres"], s["rotations"], s["radius"], s["start_position"])
    s["shape"], s["shape_noise"] = noisy_shape(s["shape"], s["radius"])
    batch = clip_inputs(s, device) | point_inputs(s, anchor[i], query_t[i], saved["query_uv"][i], device) | {k: x[None].to(device) for k, x in starts.items()}
    target = (traj[:, i] - anchor[i]) / s["unit"] / TRAJ_SCALE_DISP
    z = transform(anchor[i, None], s["E"][query_t[i]])[:, 0, 2].clamp_min(0.1)
    weight = (s["K"][query_t[i], 0, 0] * s["K"][query_t[i], 1, 1]).sqrt() / z
    segment = saved["segment"][i].long()
    slot_of = torch.full_like(segment, len(s["ids"]))
    for k, o in enumerate(s["ids"].tolist()):
        slot_of[segment == o] = k
    return (batch, target[None].to(device), (weight / weight.mean())[None].to(device), slot_of.to(device), s["centres"][None].to(device),
            s["rotations"].to(device), s["boxes"].to(device), s["boxed"].to(device))
