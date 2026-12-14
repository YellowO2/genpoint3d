import argparse
from pathlib import Path

import torch

from genpoint3d.data.clips import stream
from genpoint3d.evaluate.score import scored, summary, table
from genpoint3d.model.tracker import network
from genpoint3d.model.tracker.data import scene
from genpoint3d.model.tracker.network import CNN_PIXEL, Tracker, on_image_at, sampled
from genpoint3d.model.tracker.train import INPUT, MODE, SAME_POINT, Model

truth = {}
real_fitted, real_step, real_rollout, real_match = network.fitted, Tracker.frames_step, Tracker.rollout, Tracker.match


def rollout(self, context, patch_xyz, cnn, xyz_map, camera, *rest):
    truth["xyz_map"], truth["camera"] = xyz_map[0].float(), camera[0].float()
    return real_rollout(self, context, patch_xyz, cnn, xyz_map, camera, *rest)


def frames_step(self, frames, *rest):
    truth["t"], truth["reference"] = int(frames[0]), rest[-1]
    return real_step(self, frames, *rest)


def match(self, *rest):
    out = real_match(self, *rest)
    truth.setdefault("where", []).append(out[1])
    return out


def fitted(found, xyz, weight, position, rotation, radius):
    wheres, truth["where"] = truth.pop("where"), []
    if truth["mode"] == "model":
        return real_fitted(found, xyz, weight, position, rotation, radius)
    t, centres, rotations = truth["t"], truth["centres"], truth["rotations"]
    N = xyz.shape[2] // 2
    here = xyz[0, :, :N]
    piece = torch.einsum("sji,snj->sni", rotations[t], here - centres[t][:, None])
    labels = truth["labels"]
    uv_here = on_image_at(truth["camera"][t:t + 1], here[None])[0]
    at = (uv_here * labels.new_tensor(labels.shape[:0:-1])).floor().long()
    inside_image = (at >= 0).all(-1) & (at < labels.new_tensor(labels.shape[:0:-1])).all(-1)
    at = at.clamp(min=0).minimum(labels.new_tensor(labels.shape[:0:-1]) - 1)
    on = inside_image & (labels[t, at[..., 1], at[..., 0]] == truth["ids"][:, None])
    founds, valids = [], []
    for k, frame in enumerate((max(t - 1, 0), 0)):
        _, _, _, _, ref_position, ref_rotation = truth["reference"][k]
        X = torch.einsum("sij,snj->sni", rotations[frame], piece) + centres[frame][:, None]
        width = X.new_tensor(truth["xyz_map"].shape[-1:-3:-1])
        uv = on_image_at(truth["camera"][frame:frame + 1], X[None])[0] + CNN_PIXEL / width
        depth_there = sampled(truth["xyz_map"][frame:frame + 1], uv[None]).permute(0, 2, 3, 1)[0]
        seen = ((depth_there - X).norm(dim=-1) < SAME_POINT * radius[0][:, None]) & ((uv >= 0) & (uv <= 1)).all(-1)
        miss = (wheres[k][0].float() + truth["offsets"][k] / width - uv).mul(width).norm(dim=-1)
        truth.setdefault("misses", []).append(miss)
        founds.append(torch.einsum("sji,snj->sni", ref_rotation[0].float(), X - ref_position[0].float()[:, None]) / radius[0][:, None, None])
        valids.append(on & seen)
    true_found, valid = torch.cat(founds, 1)[None], torch.cat(valids, 1)[None]
    misses, truth["misses"] = torch.cat(truth.pop("misses"), 1)[None], []
    if truth["mode"].startswith("good moves"):
        return real_fitted(found, xyz, (valid & (misses < float(truth["mode"].split()[-2]))).float(), position, rotation, radius)
    if truth["mode"] in ("true moves", "both"):
        found = torch.where(valid[..., None], true_found, found)
    if truth["mode"] in ("true weights", "both"):
        weight = valid.float()
    return real_fitted(found, xyz, weight, position, rotation, radius)


class Swapped(Model):
    def predict(self, clip):
        s = scene(clip.name, len(clip.frames))
        truth.update(labels=s["labels"].to(self.device).long(), ids=s["ids"].to(self.device),
                     centres=s["centres"].to(self.device).float(), rotations=s["rotations"].to(self.device).float())
        return super().predict(clip)


network.fitted, Tracker.frames_step, Tracker.rollout, Tracker.match = fitted, frames_step, rollout, match
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", required=True)
p.add_argument("--clips", nargs="+", required=True)
args = p.parse_args()
weights = torch.load(args.model, map_location="cpu")
model = Swapped(len(weights["round_code"]), root=args.data)
model.net.load_state_dict(weights)
model.net.eval()
for pair in model.net.cell_read:
    for k, read in enumerate(pair):
        read.register_forward_hook(lambda m, i, o, k=k: truth.setdefault("offsets", {}).__setitem__(k, o[0].float()))
val = [Path(args.data) / "kubric" / name for name in args.clips]
rows = {}
for mode in ("model", "good moves 0.5 px", "good moves 1.0 px"):
    truth["mode"] = mode
    rows[mode] = summary([scored(model, clip, t, INPUT, False) for clip, t in stream(val, INPUT, MODE)])
    print(table({mode: rows[mode]}), flush=True)
print(table(rows))
