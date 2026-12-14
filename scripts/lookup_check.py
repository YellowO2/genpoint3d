import sys
from pathlib import Path

import torch

import genpoint3d.model.tracker.network as network
from genpoint3d.model.tracker.data import example
from genpoint3d.model.tracker.train import CLIP, Model, on

network.ROUNDS = 1
model = Model(fixed=True)
model.net.load_state_dict({k: x for k, x in torch.load(sys.argv[1], map_location=model.device).items() if not k.startswith("match_")}, strict=False)
model.net.eval()

calls = []
plain_match = network.Tracker.match


def recorded_match(self, xyz, at, turned, radius, camera, here, old):
    calls.append((xyz.float(), at.float(), turned.float(), camera, here, old))
    return plain_match(self, xyz, at, turned, radius, camera, here, old)


network.Tracker.match = recorded_match
rows = {r: {k: [] for k in ("estimate", "best match", "reach", "seen")} for r in range(2)}
for name in sys.argv[2:]:
    batch, centres, rotations, boxes, boxed, labels = on(example(name, fixed=True), model.device)
    calls.clear()
    with torch.no_grad(), model.autocast():
        out = model.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
    radius, centres, rotations = batch["radius"][0].float(), centres[0].float(), rotations.float()
    truth = network.crop(labels.float(), out["window"][0].float(), network.GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > 0.5
    xyz_map = batch["xyz_map"][0].float()
    for t in range(1, centres.shape[0]):
        for r, then in enumerate((t - 1, 0)):
            xyz, at, turned, camera, here, (pyramid, _, _, then_camera, then_position, then_rotation) = calls[2 * t + r]
            with torch.no_grad():
                width = here.new_tensor(here.shape[-1:-3:-1]).float()
                shift = network.CNN_PIXEL / width
                local = network.local_of(xyz, at, turned, radius) * radius[..., None, None]
                where = network.on_image_at(then_camera, torch.einsum("fsij,fsnj->fsni", then_rotation.float(), local) + then_position.float()[:, :, None]) + shift
                true_local = torch.einsum("sji,snj->sni", rotations[t], xyz[0] - centres[t][:, None])
                true_then = torch.einsum("sij,snj->sni", rotations[then], true_local) + centres[then][:, None]
                true_uv = network.on_image_at(then_camera, true_then[None]) + shift
                seen = ((network.sampled(xyz_map[then][None], true_uv).permute(0, 2, 3, 1) - true_then[None]).norm(dim=-1) < 0.1 * radius[None, :, None])[0]
                feature = torch.nn.functional.normalize(network.sampled(here, network.on_image_at(camera, xyz) + shift).permute(0, 2, 3, 1), dim=-1)
                step = torch.arange(-network.LOOK_RADIUS, network.LOOK_RADIUS + 1, device=where.device, dtype=torch.float32)
                grid = torch.stack(torch.meshgrid(step, step, indexing="xy"), -1).reshape(-1, 2)
                corr = torch.einsum("fcsnk,fsnc->fsnk", network.sampled(pyramid[0], where[..., None, :] + grid / width), feature)[0]
                best = where[0] + grid[corr.argmax(-1)] / width
            off = (true_uv[0] - where[0]) * width
            use = truth[t] & seen
            rows[r]["estimate"].append(off.norm(dim=-1)[use])
            rows[r]["best match"].append(((true_uv[0] - best) * width).norm(dim=-1)[use])
            rows[r]["reach"].append((off.abs().amax(-1) <= network.LOOK_RADIUS)[use].float())
            rows[r]["seen"].append(seen[truth[t]].float())

for r, label in enumerate(("previous frame", "frame 0")):
    v = {k: torch.cat(x) for k, x in rows[r].items()}
    print(f"{label}: distance to the true spot in CNN cells, median / mean: estimate {v['estimate'].median():.2f} / {v['estimate'].mean():.2f}, "
          f"best match {v['best match'].median():.2f} / {v['best match'].mean():.2f}; true spot within the 7x7 {v['reach'].mean():.3f}; cells seen in that frame {v['seen'].mean():.3f}")
