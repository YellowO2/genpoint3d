import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from genpoint3d.data.traj_scale import MATCH_SPREAD, RADIUS, REACH, TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import STATIC_M, transform

SCRATCH = Path.home() / "scratch"
CACHES = {SCRATCH / "cache" / "kubric_dense_own": SCRATCH / "cache" / "kubric_frames384",
          SCRATCH / "cache" / "kubric_more_dense_own": SCRATCH / "cache" / "kubric_more_frames384"}
DEPTH = ".depth.npy"
STRIDE = 4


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


def id_cards(context, query_t, uv, hw):
    H, W = hw
    g = math.isqrt(context.shape[1])
    grid = ((uv.float() + 0.5) / torch.tensor([W, H]) * 2 - 1)[None, :, None]
    out = torch.zeros(len(uv), context.shape[-1])
    for t in query_t.unique().tolist():
        m = query_t == t
        feat = context[t].float().T.reshape(1, -1, g, g)
        out[m] = F.grid_sample(feat, grid[:, m], padding_mode="border", align_corners=False)[0, :, :, 0].T
    return out


def scene(name, frames=None):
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
            "patch_xyz": p * (RADIUS / p.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1) / unit, "proj": proj}


def near(s, anchor, query_t):
    return transform(anchor[:, None], s["E"][query_t])[:, 0].norm(dim=-1) <= REACH


def clip_inputs(s, device):
    return {k: s[k][None].to(device) for k in ("context", "patch_xyz", "proj")}


def point_inputs(s, anchor, query_t, query_uv, device):
    return {"anchor": (anchor / s["unit"])[None].to(device), "query_t": query_t[None].to(device),
            "id_card": id_cards(s["context"], query_t, query_uv, s["hw"])[None].to(device)}


def example(name, points, device):
    s = scene(name)
    saved = s["saved"]
    traj, anchor = saved["traj_metric"].float(), saved["anchor_metric"].float()
    query_t = saved["query_t"].long()
    i = torch.nonzero(near(s, anchor, query_t))[:, 0]
    i = i[torch.randperm(len(i))[:points]]
    batch = clip_inputs(s, device) | point_inputs(s, anchor[i], query_t[i], saved["query_uv"][i], device)
    target = (traj[:, i] - anchor[i]) / s["unit"] / TRAJ_SCALE_DISP
    z = transform(anchor[i, None], s["E"][query_t[i]])[:, 0, 2].clamp_min(0.1)
    weight = (s["K"][query_t[i], 0, 0] * s["K"][query_t[i], 1, 1]).sqrt() / z
    segment = saved["segment"][i].long()
    moves = torch.zeros(int(segment.max()) + 1, dtype=torch.bool)
    moves[segment[(traj[:, i] - anchor[i]).norm(dim=-1).amax(0) > STATIC_M]] = True
    centre = (saved["centre_metric"][:, i].float() / s["unit"] / TRAJ_SCALE_DISP)[None].to(device)
    return batch, target[None].to(device), (weight / weight.mean())[None].to(device), torch.where(moves[segment], segment, 0).to(device), centre
