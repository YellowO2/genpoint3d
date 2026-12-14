import argparse

import torch

from genpoint3d.model.tracker.data import clip_inputs, scene
from genpoint3d.model.tracker.network import CNN_PIXEL, LOOK_LEVELS, LOOK_RADIUS, GRID, crop, on_image_at, sampled
from genpoint3d.model.tracker.train import CELL_ON, CLIP, FLOW_MAX, SAME_POINT, Model

BINS = (0, 0.5, 1, 2, 4, 8, 16, 24)

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--clip", required=True)
args = p.parse_args()
weights = torch.load(args.model, map_location="cpu")
model = Model(len(weights["round_code"]))
model.net.load_state_dict(weights)
model.net.eval()
s = scene(args.clip)
batch = clip_inputs(s, model.device)
seen_by_reader = {}
for r, pair in enumerate(model.net.cell_read):
    for k, read in enumerate(pair):
        read.register_forward_hook(lambda m, i, o, key=(r, k): seen_by_reader.setdefault(key, []).append(i[0].float()))
CORR = LOOK_LEVELS * (2 * LOOK_RADIUS + 1) ** 2
with torch.no_grad(), model.autocast():
    out = model.net.rollout(*(batch[k] for k in CLIP), batch["start_position"])
centres, rotations = s["centres"].to(model.device).float(), s["rotations"].to(model.device).float()
everywhere = (s["labels"][:, None] == s["ids"][:, None, None]).to(model.device)
camera, xyz_map, radius = batch["camera"][0].float(), batch["xyz_map"][0].float(), batch["radius"][0].float()
T = len(centres)
for r in range(out["rounds_where"].shape[3]):
    where, offset, xyz, window = (out[k][0][:, :, r].float() for k in ("rounds_where", "rounds_offset", "rounds_xyz", "rounds_window"))
    on = crop(everywhere.float(), window, GRID).diagonal(dim1=1, dim2=3).transpose(1, 2) > CELL_ON
    piece = torch.einsum("tsji,tsnj->tsni", rotations, xyz - centres[:, :, None])
    width = xyz_map.new_tensor(xyz_map.shape[-1:-3:-1])
    for k, then in enumerate((torch.arange(T).sub(1).clamp(min=0), torch.zeros(T, dtype=torch.long))):
        X = torch.einsum("tsij,tsnj->tsni", rotations[then], piece) + centres[then][:, :, None]
        uv = on_image_at(camera[then], X) + CNN_PIXEL / width
        seen = ((sampled(xyz_map[then], uv).permute(0, 2, 3, 1) - X).norm(dim=-1) < SAME_POINT * radius[:, None]) & ((uv >= 0) & (uv <= 1)).all(-1)
        target = (uv - where[:, :, k]) * width
        valid = on & seen & (target.abs() < FLOW_MAX).all(-1)
        size, miss = target.norm(dim=-1)[valid], (offset[:, :, k] - target).norm(dim=-1)[valid]
        each = torch.cat(seen_by_reader[(r, k)])
        peak0, peak1 = ((each[..., CORR + 3 * l:CORR + 3 * l + 2] - target).norm(dim=-1)[valid] for l in (0, 1))
        step = torch.arange(-LOOK_RADIUS, LOOK_RADIUS + 1, device=each.device, dtype=torch.float32)
        grid = torch.stack(torch.meshgrid(step, step, indexing="xy"), -1).reshape(-1, 2)
        corr0 = each[..., :grid.shape[0]]
        best = (grid[corr0.argmax(-1)] - target).norm(dim=-1)[valid]
        spread = (corr0.amax(-1) - corr0.mean(-1))[valid]
        print(f"round {r + 1} {'previous' if k == 0 else 'first'}: {int(valid.sum())} cells, map width {int(width[0])}")
        for lo, hi in zip(BINS, BINS[1:]):
            inside = (size >= lo) & (size < hi)
            if inside.any():
                print(f"  true move {lo:>4}-{hi:<3} px: {int(inside.sum()):>6} cells, error median: reader {miss[inside].median():.2f}, level-0 peak {peak0[inside].median():.2f}, level-1 peak {peak1[inside].median():.2f}, level-0 best {best[inside].median():.2f}, peak minus mean {spread[inside].median():.2f}")
