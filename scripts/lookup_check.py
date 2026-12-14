import os
import sys

import torch

import genpoint3d.model.tracker.network as network
from genpoint3d.data.clips import split
from genpoint3d.model.tracker.data import example
from genpoint3d.model.tracker.train import CLIP, Model, on

network.ROUNDS = 1
root = os.path.expanduser("~/scratch")
model = Model(fixed=True, root=root)
model.net.load_state_dict({k: x for k, x in torch.load(sys.argv[1], map_location=model.device).items() if not k.startswith("match_")}, strict=False)
model.net.eval()

calls = []
plain_match = network.Tracker.match


def recorded_match(self, xyz, at, turned, radius, camera, here, old):
    calls.append((xyz.float(), at.float(), turned.float(), camera, here, old))
    return plain_match(self, xyz, at, turned, radius, camera, here, old)


network.Tracker.match = recorded_match
rows = {k: [] for k in ("best single", "best possible", "no motion")}
for path in split(root, "val")[:10]:
    batch, centres, rotations, boxes, boxed, labels = on(example(path.name, fixed=True), model.device)
    calls.clear()
    with torch.no_grad(), model.autocast():
        out = model.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
    radius, centres, rotations = batch["radius"][0].float(), centres[0].float(), rotations.float()
    truth = network.crop(labels.float(), out["window"][0].float(), network.GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > 0.5
    xyz_map = batch["xyz_map"][0].float()

    def in_object(xyz, t):
        return torch.einsum("sji,s...j->s...i", rotations[t], xyz - centres[t].view(-1, *[1] * (xyz.dim() - 2), 3)) / radius.view(-1, *[1] * (xyz.dim() - 1))

    T = centres.shape[0]
    for t in range(1, T):
        for r, then in enumerate((t - 1, 0)):
            xyz, at, turned, camera, here, (pyramid, _, _, then_camera, then_position, then_rotation) = calls[2 * t + r]
            with torch.no_grad():
                local = network.local_of(xyz, at, turned, radius) * radius[..., None, None]
                shift = network.CNN_PIXEL / here.new_tensor(here.shape[-1:-3:-1]).float()
                where = network.on_image_at(then_camera, torch.einsum("fsij,fsnj->fsni", then_rotation.float(), local) + then_position.float()[:, :, None]) + shift
                feature = torch.nn.functional.normalize(network.sampled(here, network.on_image_at(camera, xyz) + shift).permute(0, 2, 3, 1), dim=-1)
                step = torch.arange(-network.LOOK_RADIUS, network.LOOK_RADIUS + 1, device=where.device, dtype=torch.float32)
                grid = torch.stack(torch.meshgrid(step, step, indexing="xy"), -1).reshape(-1, 2)
                width = pyramid[0].new_tensor(pyramid[0].shape[-1:-3:-1]).float()
                spots = where[..., None, :] + grid / width
                look = network.sampled(pyramid[0], spots)
                corr = torch.einsum("fcsnk,fsnc->fsnk", look, feature)[0]
                old_xyz = network.sampled(xyz_map[then][None], spots).permute(0, 2, 3, 4, 1)[0]
            now = in_object(xyz[0], t)
            old = in_object(old_xyz, then)
            gap = (old - now[:, :, None]).abs().sum(-1)
            use = truth[t]
            errors = {"best single": gap.gather(-1, corr.argmax(-1, keepdim=True))[..., 0], "best possible": gap.amin(-1),
                      "no motion": (in_object(xyz[0], then) - now).abs().sum(-1)}
            for k, e in errors.items():
                rows[k].append((r, e[use]))

for r, name in enumerate(("previous frame", "frame 0")):
    print(name, {k: round(torch.cat([e for i, e in v if i == r]).mean().item(), 3) for k, v in rows.items()})
