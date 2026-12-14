import argparse

import torch
from torch import nn

from genpoint3d.data.clips import split, stream
from genpoint3d.evaluate.score import scored, summary, table
from genpoint3d.model.tracker.data import scene
from genpoint3d.model.tracker.network import CNN_PIXEL, LOOK_LEVELS, LOOK_RADIUS, Tracker, on_image_at, sampled
from genpoint3d.model.tracker.train import INPUT, MODE, Model

MIN_PIXELS = 6
HUBER = 0.05
SAME_POINT = 0.1


def kabsch(p, x, w):
    w = w / w.sum()
    pm, xm = (w[:, None] * p).sum(0), (w[:, None] * x).sum(0)
    U, _, Vt = torch.linalg.svd(((p - pm) * w[:, None]).T @ (x - xm))
    d = torch.sign(torch.linalg.det(Vt.T @ U.T))
    R = Vt.T @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ U.T
    return xm - R @ pm, R


class MatchAndFit:
    encoder = None

    def __init__(self, refs, from_truth, search=True):
        self.refs, self.from_truth, self.search = refs, from_truth, search

    def matched(self, pyramid, xyz_map, labels, camera, frame, uv, feature, s):
        width = torch.tensor(pyramid[0].shape[-1:-3:-1], device=uv.device).float()
        step = torch.arange(-LOOK_RADIUS, LOOK_RADIUS + 1, device=uv.device).float()
        grid = torch.stack(torch.meshgrid(step, step, indexing="xy"), -1).reshape(-1, 2)
        for level in reversed(range(LOOK_LEVELS)) if self.search else ():
            around = uv[:, None] + grid * 2 ** level / width
            corr = torch.einsum("cpk,pc->pk", sampled(pyramid[level][frame:frame + 1], around[None, None])[0, :, 0], feature)
            uv = around[torch.arange(len(uv)), corr.argmax(-1)]
        X = sampled(xyz_map[frame:frame + 1], uv[None, None])[0, :, 0].T
        at = ((uv - CNN_PIXEL / width) * width).floor().long()
        seen = (at >= 0).all(-1) & (at < width.long()).all(-1)
        at = at.clamp(min=0).minimum(width.long() - 1)
        return X, seen & (labels[frame, at[:, 1], at[:, 0]] == self.ids[s])

    @torch.autocast("cuda", enabled=False)
    def rollout(self, context, patch_xyz, cnn, xyz_map, camera, focal, unit, radius, alive, shape, shape_noise, start_position):
        pyramid = Tracker.pyramid(cnn[0])
        xyz_map, camera, radius, labels = xyz_map[0].float(), camera[0].float(), radius[0].float(), self.labels
        T, S = xyz_map.shape[0], radius.shape[0]
        position = [start_position[0].float()]
        rotation = [torch.eye(3, device=radius.device).expand(S, 3, 3)]
        cnn_unit = nn.functional.normalize(cnn[0].float(), dim=1)
        for t in range(1, T):
            back = position[-2] if t > 1 else position[-1]
            turn = rotation[-1] @ rotation[-2].transpose(-1, -2) if t > 1 else rotation[-1]
            guess_c, guess_R = 2 * position[-1] - back, turn @ rotation[-1] if t > 1 else rotation[-1]
            if self.from_truth:
                guess_c, guess_R = self.centres[t], self.rotations[t]
            new_c, new_R = guess_c.clone(), guess_R.clone()
            for s in range(S):
                rows, cols = torch.nonzero(labels[t] == self.ids[s], as_tuple=True)
                if len(rows) < MIN_PIXELS:
                    continue
                X = xyz_map[t, :, rows, cols].T
                feature = cnn_unit[t, :, rows, cols].T
                p = (X - guess_c[s]) @ guess_R[s]
                pairs_p, pairs_x = [], []
                for ref in self.refs:
                    frame = t - 1 if ref == "previous" else 0
                    then = p @ rotation[frame][s].T + position[frame][s]
                    uv = on_image_at(camera[frame:frame + 1], then[None, None])[0, 0] + CNN_PIXEL / torch.tensor(cnn.shape[-1:-3:-1], device=X.device).float()
                    found, keep = self.matched(pyramid, xyz_map, labels, camera, frame, uv, feature, s)
                    keep &= (found - then).norm(dim=-1) < SAME_POINT * radius[s]
                    pairs_p.append(((found - position[frame][s]) @ rotation[frame][s])[keep])
                    pairs_x.append(X[keep])
                pp, xx = torch.cat(pairs_p), torch.cat(pairs_x)
                if len(pp) < MIN_PIXELS:
                    continue
                w = torch.ones(len(pp), device=pp.device)
                for _ in range(4):
                    c, R = kabsch(pp, xx, w)
                    w = 1 / ((pp @ R.T + c - xx).norm(dim=-1) / radius[s]).clamp_min(HUBER)
                new_c[s], new_R[s] = c, R
            position.append(new_c)
            rotation.append(new_R)
        return {"position": torch.stack(position)[None], "rotation": torch.stack(rotation)[None]}


class Oracle(Model):
    def predict(self, clip):
        s = scene(clip.name, len(clip.frames))
        self.net.labels, self.net.ids = s["labels"].to(self.device).long(), s["ids"].to(self.device)
        self.net.centres, self.net.rotations = s["centres"].to(self.device).float(), s["rotations"].to(self.device).float()
        return super().predict(clip)


p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--val-clips", type=int, default=10)
args = p.parse_args()
val = split(args.data, "val")[:args.val_clips]
rows = {}
for name, refs, from_truth, search in (("true spot, frame 0", ("first",), True, False), ("search from truth, both", ("previous", "first"), True, True),
                                       ("search from guess, both", ("previous", "first"), False, True), ("search from guess, frame 0", ("first",), False, True)):
    model = Oracle(1, root=args.data)
    model.net = MatchAndFit(refs, from_truth, search)
    rows[name] = summary([scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)])
    print(table({name: rows[name]}), flush=True)
print(table(rows))
