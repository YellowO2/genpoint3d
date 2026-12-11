from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from genpoint3d.CachedClip import CachedClip
from genpoint3d.harness.run import STEPS
from genpoint3d.tools.cell_depth import STRIDE, cell_depth
from genpoint3d.tools.traj_scale import REACH
from genpoint3d.train.Hardware import Hardware
from genpoint3d.train.Optimiser import Optimiser
from genpoint3d.train.Settings import Settings
from genpoint3d.train.data.ClipDataset import DEPTH, ClipDataset, answer_data
from genpoint3d.train.learn import learn
from genpoint3d.train.model.build_model import build_model
from genpoint3d.train.score.Predictor import Predictor
from genpoint3d.train.score.ScoreSettings import ScoreSettings
from genpoint3d.train.tools.batch import black_out, fine_inputs, to_device, to_metres, visual_mask
from genpoint3d.train.tools.regress import object_places
from genpoint3d.train.tools.track import track_loss

SCRATCH = Path.home() / "scratch"
WEEK14 = SCRATCH / "genpoint3d" / "outputs" / "points_1000_follow_fit" / "best.pt"
START = SCRATCH / "genpoint3d" / "outputs" / "look_back" / "best.pt"
ADT_CACHE, ADT_FRAMES = SCRATCH / "cache" / "adt_dp2", SCRATCH / "cache" / "adt_dp2_frames384"
CACHES = {SCRATCH / "cache" / "kubric_dense_own": SCRATCH / "cache" / "kubric_frames384",
          SCRATCH / "cache" / "kubric_more_dense_own": SCRATCH / "cache" / "kubric_more_frames384",
          ADT_CACHE: ADT_FRAMES}
POINTS = 1000
CHUNK, FILL, SEED = 256, 1000, 0
RENAMED = {"slot_out.0.": "slot_mid.0.", "slot_out.2.": "slot_mid.2.", "slot_out.4.": "slot_out."}
NEW = ("select_out.", "bar_out.")
START_TOL_PX = 0.5


def renamed(key):
    for old, new in RENAMED.items():
        if key.startswith(old):
            return new + key[len(old):]
    return key


def load_week14(net, weights):
    missing, unexpected = net.load_state_dict({renamed(k): v for k, v in weights.items()}, strict=False)
    untaught = [k for k in missing if not k.startswith(NEW)]
    if unexpected or untaught:
        raise ValueError(f"{START} does not fit the model: missing {untaught}, unexpected {unexpected}")


def source(name):
    found = [(cache, frames) for cache, frames in CACHES.items() if (cache / f"{name}.pt").exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"clip {name} is in {len(found)} of the caches {list(CACHES)}")
    return found[0]


def same_depth(clip, frames):
    cells = np.load(Path(frames) / f"{clip.name}{DEPTH}")
    want = cell_depth(clip.depth, cells.shape[-1] * STRIDE)
    if not np.allclose(cells[: len(want)], want, rtol=1e-5):
        raise ValueError(f"clip {clip.name}: the depth in {frames} is not the depth the harness gave")


def starts(clip, K, cam0_to_cam):
    xyz, t = torch.from_numpy(clip.query_xyz).float(), torch.from_numpy(clip.query_t).long()
    seen_from = (cam0_to_cam[t, :3, :3] @ xyz[..., None])[..., 0] + cam0_to_cam[t, :3, 3]
    px = (K[t] @ seen_from[..., None])[..., 0]
    off = (px[:, :2] / px[:, 2:] - torch.from_numpy(clip.query_xy).float()).norm(dim=-1).median().item()
    if off > START_TOL_PX:
        raise ValueError(f"clip {clip.name}: the query starts land {off:.2f} px from their query pixels through the "
                         "cache's cameras, so the harness and the cache do not agree")
    return xyz, seen_from


def in_metres(fit, batch):
    scale, mean = batch["norm_scale"].float(), batch["norm_mean"].float()
    metres = lambda x: x.float() * scale[:, None, None, None] + mean[:, None, None, :]
    return {**fit, "pos": metres(fit["pos"]), "tips": None if fit["tips"] is None else metres(fit["tips"]),
            "fall": fit["fall"].float() * scale[:, None]}


def chunks(n, size):
    order = np.random.default_rng(SEED).permutation(n)
    k = -(-n // size)
    return [np.sort(order[i::k]) for i in range(k)]


def queries(clip):
    cache, frames = source(clip.name)
    cached = CachedClip.from_dict(torch.load(cache / f"{clip.name}.pt", weights_only=False))
    T = cached.traj.shape[0]
    if T < clip.length or tuple(cached.hw) != clip.frames.shape[1:3]:
        raise ValueError(f"clip {clip.name}: cache {T} frames at {cached.hw}, harness {clip.length} at "
                         f"{clip.frames.shape[1:3]}")
    same_depth(clip, frames)
    uv, t = torch.from_numpy(clip.query_xy).float(), torch.from_numpy(clip.query_t).long()
    anchor, seen_from = starts(clip, cached.intrinsics.float(), cached.extrinsics.float())
    near = seen_from.norm(dim=-1) <= REACH
    return cached, frames, uv, t, anchor, near


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ckpt = torch.load(WEEK14, map_location="cpu", weights_only=False)
        s = Settings.saved(ckpt["args"])
        s.points, s.steps = POINTS, STEPS
        probe = CachedClip.from_dict(torch.load(next(iter(CACHES)) / "000000.pt", weights_only=False))
        self.settings, self.hardware = s, Hardware.pick(s)
        self.net = build_model(s, probe.feat_dim).to(self.hardware.device)
        self.net.load_state_dict(ckpt["model"])
        self.optimiser = Optimiser(self.net, s, self.hardware)
        self.clips_seen = 0
        self.read_off_bodies, self.kept = False, None

    def train_step(self, clip, truth):
        s = self.settings
        cache, frames = source(clip.name)
        data = ClipDataset([cache / f"{clip.name}.pt"], s.asked, frames=frames, asked=0, spawn_gap=s.spawn_gap,
                           view=(s.min_context, s.max_gap))
        losses = learn(self.net, default_collate([data[0]]), s, self.hardware)
        self.optimiser.step(self.net)
        return losses.method

    def predict(self, clip):
        s, dev, given = self.settings, self.hardware.device, len(clip.frames)
        cached, frames, uv, t, anchor, near = queries(clip)
        T, idx = cached.traj.shape[0], torch.nonzero(near)[:, 0]
        self.optimiser.swap_in_average(self.net)
        predictor = Predictor(self.net, ScoreSettings.of_run(s, dev, self.hardware.amp, given if given < T else 0, fill=FILL))
        pred = anchor[None].expand(T, -1, -1).clone()
        visible = torch.zeros(T, len(anchor), dtype=torch.bool)
        with torch.no_grad():
            for part in chunks(len(idx), CHUNK):
                i, n = idx[part], len(part)
                asked = replace(cached, traj=anchor[i][None].expand(T, n, 3).clone(), anchor=anchor[i],
                                visibility=torch.zeros(T, n, dtype=torch.bool), query_uv=uv[i], query_t=t[i],
                                segment=None, centre=None, id_card=cached.id_card.new_zeros(n, cached.id_card.shape[1]))
                b = default_collate([ClipDataset([asked], n, resample=False, frames=frames)[0]])
                b["frames"] = black_out(b["frames"], visual_mask(b, torch.tensor([given])))
                predictor.served = self.clips_seen
                out = predictor(b)
                if out.tracks.shape[2] != n:
                    raise ValueError(f"clip {clip.name}: {n} points asked, {out.tracks.shape[2]} answered")
                fit = in_metres(out.fit, out.batch)
                if self.kept is not None:
                    self.kept.append((i, {k: v.cpu() if torch.is_tensor(v) else v for k, v in fit.items()}, out.asked[0].cpu()))
                pred[:, i] = object_places(**fit)[0][0][:, out.asked[0]].cpu() if self.read_off_bodies else \
                    to_metres(out.tracks.float(), out.batch)[0].cpu()
                visible[:, i] = (out.visibility[0] > 0).cpu()
        predictor.done()
        self.optimiser.swap_out_average(self.net)
        self.clips_seen += 1
        return pred[: clip.length].double().numpy(), visible[: clip.length].numpy()


class LookBack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ckpt = torch.load(START, map_location="cpu", weights_only=False)
        s = Settings.saved(ckpt["args"])
        s.points, s.steps = POINTS, STEPS
        s.objects, s.assets = str(SCRATCH / "movi_objects"), str(SCRATCH / "gso")
        probe = CachedClip.from_dict(torch.load(next(iter(CACHES)) / "000000.pt", weights_only=False))
        self.settings, self.hardware = s, Hardware.pick(s)
        self.net = build_model(s, probe.feat_dim).to(self.hardware.device)
        load_week14(self.net, ckpt["model"])
        self.optimiser = Optimiser(self.net, s, self.hardware)

    def train_step(self, clip, truth):
        s = self.settings
        cache, frames = source(clip.name)
        data = ClipDataset([cache / f"{clip.name}.pt"], s.asked, frames=frames, asked=0, spawn_gap=s.spawn_gap,
                           view=(s.min_context, s.max_gap), **answer_data(s))
        losses = learn(self.net, default_collate([data[0]]), s, self.hardware)
        self.optimiser.step(self.net)
        return losses.method

    def queries(self, clip):
        cache, frames = source(clip.name)
        cached = CachedClip.from_dict(torch.load(cache / f"{clip.name}.pt", weights_only=False))
        T = cached.traj.shape[0]
        if T != clip.length or tuple(cached.hw) != clip.frames.shape[1:3]:
            raise ValueError(f"clip {clip.name}: cache {T} frames at {cached.hw}, harness {clip.length} at "
                             f"{clip.frames.shape[1:3]}")
        same_depth(clip, frames)
        uv, t = torch.from_numpy(clip.query_xy).float(), torch.from_numpy(clip.query_t).long()
        anchor, seen_from = starts(clip, cached.intrinsics.float(), cached.extrinsics.float())
        near = seen_from.norm(dim=-1) <= REACH
        n = int(near.sum())
        asked = replace(cached, traj=anchor[near][None].expand(T, n, 3).clone(), anchor=anchor[near],
                        visibility=torch.zeros(T, n, dtype=torch.bool), query_uv=uv[near], query_t=t[near],
                        segment=None, centre=None, id_card=cached.id_card.new_zeros(n, cached.id_card.shape[1]))
        return asked, frames, anchor, near

    def predict(self, clip):
        s, dev = self.settings, self.hardware.device
        asked, frames, anchor, near = self.queries(clip)
        item = ClipDataset([asked], asked.traj.shape[1], resample=False, frames=frames)[0]
        b = to_device(default_collate([item]), dev)
        view = visual_mask(b, torch.tensor([len(clip.frames)], device=dev))
        b["frames"] = black_out(b["frames"], view)
        self.optimiser.swap_in_average(self.net)
        self.net.eval()
        with torch.no_grad():
            fine = fine_inputs(self.net, b, self.hardware.amp)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.hardware.amp):
                _, out = track_loss(self.net, b["traj"], b["anchor"], mask=b["visibility"], rounds=s.rounds,
                                    context=b["context"], visual_mask=view, id_card=b["id_card"],
                                    patch_xyz=b["patch_xyz"], **fine)
        self.net.train()
        self.optimiser.swap_out_average(self.net)
        pred = anchor[None].expand(clip.length, -1, -1).clone()
        pred[:, near] = to_metres(out["tracks"].float(), b)[0].cpu()
        return pred.double().numpy()
