import dataclasses
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from genpoint3d.week14.CachedClip import CachedClip
from genpoint3d.week14.tools.feature_lookup import id_cards
from genpoint3d.week14.NormStats import NormStats
from genpoint3d.data.traj_scale import (GRAVITY, GRAVITY_REF, MATCH_SPREAD, RADIUS, REACH, SCENE_SCALE,
                                         TRAJ_SCALE_DISP)
from genpoint3d.week14.train.tools.batch import cell_xyz, random_view, whole_frames
from genpoint3d.evaluate.score import resize_intrinsics, transform
from genpoint3d.week14.train.tools.camera import image_projection, to_pixels
from genpoint3d.week14.train.tools.farthest_first import GAP, add_points, spacing
from genpoint3d.week14.train.tools.frame_spread import frame_spread

DEPTH = ".depth.npy"


class ClipDataset(Dataset):
    def __init__(self, clips: list[Path | dict], num_points: int, resample: bool = True,
                 frames: Path | dict[Path, Path] | None = None, query_before: int = 0,
                 asked: int = 0, spawn_gap: float = GAP, view: tuple[int, int] | None = None):
        self.clips, self.num_points, self.resample = clips, num_points, resample
        self.frames, self.query_before = frames, query_before
        self.asked, self.spawn_gap, self.view = asked, spawn_gap, view
        self.traj_scale = TRAJ_SCALE_DISP

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        c = self.clips[i]
        frames_dir = self.frames.get(c.parent) if isinstance(self.frames, dict) else self.frames
        if isinstance(c, Path):
            c = torch.load(c, weights_only=False)
        clip = _near(c if isinstance(c, CachedClip) else CachedClip.from_dict(c))
        view = torch.zeros(0)
        whole = torch.ones(clip.traj.shape[0], dtype=torch.bool)
        if self.view is not None:
            view = random_view(clip.traj.shape[0], *self.view)
            whole = whole_frames(view)
        if self.query_before:
            whole = whole & (torch.arange(clip.traj.shape[0]) < self.query_before)
        n_all = clip.traj.shape[1]
        asked = torch.ones(n_all, dtype=torch.bool)
        if self.asked:
            order = torch.randperm(n_all) if self.resample else torch.arange(n_all)
            clip, asked = _spawned(clip, self.num_points, self.asked, self.spawn_gap, whole, order)
        elif self.view is not None:
            clip = _points(clip, torch.nonzero(whole[_query_frames(clip)])[:, 0])
            asked = asked[: clip.traj.shape[1]]

        frames = depth = torch.zeros(0)
        if frames_dir is not None:
            frames = torch.from_numpy(np.load(frames_dir / f"{clip.seq_id}.npy"))
            if frames.shape[0] != clip.traj.shape[0]:
                raise ValueError(f"clip {clip.seq_id}: {frames.shape[0]} cached frames "
                                 f"for a {clip.traj.shape[0]}-frame track")
            depth = torch.from_numpy(np.load(frames_dir / f"{clip.seq_id}{DEPTH}"))
        unit = _clip_unit(depth, clip) if depth.numel() else torch.tensor(SCENE_SCALE)
        n = NormStats(torch.zeros(3), unit, torch.tensor(1.0))
        gravity = GRAVITY / clip.fps ** 2 / unit / GRAVITY_REF
        known = clip.up is not None
        down = -clip.up.float() / clip.up.float().norm() if known else torch.zeros(3)
        traj, anchor = n.apply(clip.traj), n.apply(clip.anchor)
        pxyz = None
        if clip.patch_xyz is not None:
            p = clip.patch_xyz.float()
            pxyz = n.apply(p * (RADIUS / p.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1))
        offset = anchor[None].clone()
        traj = traj - offset
        traj = traj / self.traj_scale
        vis = clip.visibility
        id_card = clip.id_card
        segment = (clip.segment.long() if clip.segment is not None
                   else torch.full((traj.shape[1],), -1, dtype=torch.long))
        centre_known = (torch.isfinite(clip.centre).all(-1).all(0) if clip.centre is not None
                        else torch.zeros(traj.shape[1], dtype=torch.bool))
        centre = ((n.apply(clip.centre.float().nan_to_num()) - offset) / self.traj_scale * centre_known[:, None]
                  if clip.centre is not None else torch.zeros_like(traj))
        query_t = _query_frames(clip)
        if id_card is not None and clip.context is not None:
            id_card = id_cards(clip.context, query_t, clip.query_uv, clip.hw).to(id_card.dtype)
        if self.query_before:
            keep = query_t < self.query_before
            traj, anchor, vis, query_t, offset = traj[:, keep], anchor[keep], vis[:, keep], query_t[keep], offset[:, keep]
            segment, centre, centre_known, asked = segment[keep], centre[:, keep], centre_known[keep], asked[keep]
            if id_card is not None:
                id_card = id_card[keep]
        n_pts = traj.shape[1]
        if self.num_points < n_pts:
            idx = (torch.randperm(n_pts)[: self.num_points] if self.resample
                   else torch.arange(self.num_points))
            traj, anchor, vis, query_t = traj[:, idx], anchor[idx], vis[:, idx], query_t[idx]
            offset = offset[:, idx]
            segment, centre, centre_known, asked = segment[idx], centre[:, idx], centre_known[idx], asked[idx]
            if id_card is not None:
                id_card = id_card[idx]

        ctx = clip.context
        norm = NormStats(n.mean, n.scale, torch.tensor(self.traj_scale))
        return {
            "traj": traj, "anchor": anchor, "visibility": vis, "query_t": query_t, "segment": segment,
            "asked": asked,
            "view": view,
            "centre": centre, "centre_known": centre_known,
            "gravity": gravity, "down": down, "down_known": torch.tensor(known),
            "context": ctx if ctx is not None else torch.zeros(0),
            "id_card": id_card if id_card is not None else torch.zeros(0),
            "patch_xyz": pxyz if pxyz is not None else torch.zeros(0),
            "frames": frames,
            "depth": depth,
            "intrinsics": clip.intrinsics,
            "intrinsics_256": resize_intrinsics(clip.intrinsics, clip.hw),
            "extrinsics": clip.extrinsics,
            "hw": torch.tensor(clip.hw),
            "norm_mean": norm.mean,
            "norm_scale": norm.scale,
            "norm_traj_scale": norm.traj_scale,
            "norm_offset": offset,
        }

    @staticmethod
    def frames_dir(path: str | None, clips: list, res: int) -> Path:
        if not path:
            raise SystemExit("pass --frames-cache, a directory from scripts/cache_frames.py")
        d = Path(path)
        for kind, suffix, size in (("frames", ".npy", res), ("depth", DEPTH, res // 4)):
            missing = [c.stem for c in clips if not (d / f"{c.stem}{suffix}").exists()]
            if missing:
                raise SystemExit(f"{len(missing)} of {len(clips)} clips have no {kind} in {d} "
                                 f"({' '.join(missing[:5])}{' ...' if len(missing) > 5 else ''})"
                                 " -- run scripts/cache_frames.py")
            got = np.load(d / f"{clips[0].stem}{suffix}", mmap_mode="r").shape[1:3] if clips else (size, size)
            if got != (size, size):
                raise SystemExit(f"{kind} in {d} are {got[0]}x{got[1]}, --fine-res {res} needs {size}x{size}")
        return d


def _clip_unit(depth: torch.Tensor, clip: CachedClip) -> torch.Tensor:
    proj = image_projection(clip.intrinsics[None, :1], clip.extrinsics[None, :1], torch.tensor(clip.hw)[None],
                            torch.ones(1), torch.zeros(1, 3))
    first = cell_xyz(depth[None, :1].float(), proj)[:, 0]
    return frame_spread(first)[1][0] / MATCH_SPREAD


def _query_frames(clip: CachedClip) -> torch.Tensor:
    return torch.zeros(clip.traj.shape[1], dtype=torch.long) if clip.query_t is None else clip.query_t.long()


def _spawned(clip: CachedClip, num_points: int, ask: int, gap: float, whole: torch.Tensor,
             order: torch.Tensor, flat: float = 0.0) -> tuple[CachedClip, torch.Tensor]:
    T, N = clip.visibility.shape
    q = _query_frames(clip)
    order = order[whole[q][order]]
    asked = order[:ask]
    vis = clip.visibility.bool()
    cam = transform(clip.traj.float(), clip.extrinsics.float())
    uv = to_pixels(cam, clip.intrinsics.float())
    there = torch.zeros(T, N, dtype=torch.bool)
    there[:, asked] = q[asked][None] <= torch.arange(T)[:, None]

    def taken(born):
        t = torch.zeros(N, dtype=torch.bool)
        t[asked] = True
        t[[k for _, k in born]] = True
        return t

    def candidates(t, born):
        c = torch.nonzero(vis[t] & ~taken(born))[:, 0]
        return uv[t, c], c, spacing(cam[t, c, 2], float(clip.intrinsics[t, 0, 0]), clip.hw[1], gap)

    def covering(t, born):
        on = there[t] & vis[t]
        on[[k for t0, k in born if t0 <= t and vis[t, k]]] = True
        return uv[t, on]

    def surface(t, born):
        c, on = candidates(t, born)[1], there[t] & vis[t]
        on[[k for t0, k in born if t0 <= t and vis[t, k]]] = True
        return clip.traj[t, c].float(), clip.segment[c], clip.traj[t, on].float(), clip.segment[on]

    born = add_points(torch.nonzero(whole)[:, 0].tolist(), num_points - len(asked), candidates, covering,
                      surface if flat else None, flat)
    keep, _ = torch.sort(torch.cat([asked, torch.tensor([k for _, k in born], dtype=torch.long)]))
    is_asked = torch.zeros(N, dtype=torch.bool)
    is_asked[asked] = True
    if born:
        b = torch.tensor([k for _, k in born])
        start = q.clone()
        start[b] = torch.tensor([t for t, _ in born])
        n = torch.arange(N)
        anchor, query_uv = clip.anchor.clone(), clip.query_uv.clone()
        anchor[b] = clip.traj[start[b], n[b]].to(anchor.dtype)
        query_uv[b] = uv[start[b], n[b]].to(query_uv.dtype)
        clip = dataclasses.replace(clip, anchor=anchor, query_uv=query_uv, query_t=start)
    return _points(clip, keep), is_asked[keep]


def _points(clip: CachedClip, keep: torch.Tensor) -> CachedClip:
    per_point = dict(traj=clip.traj[:, keep], anchor=clip.anchor[keep], visibility=clip.visibility[:, keep],
                     query_uv=clip.query_uv[keep])
    for k in ("query_t", "id_card", "segment"):
        if getattr(clip, k) is not None:
            per_point[k] = getattr(clip, k)[keep]
    if clip.centre is not None:
        per_point["centre"] = clip.centre[:, keep]
    return dataclasses.replace(clip, **per_point)


def _near(clip: CachedClip) -> CachedClip:
    q = _query_frames(clip)
    n = torch.arange(len(q))
    keep = transform(clip.traj[q, n].float()[:, None], clip.extrinsics[q].float())[:, 0].norm(dim=-1) <= REACH
    if keep.all():
        return clip
    return _points(clip, keep)
