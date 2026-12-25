# box: the brain itself learns: Pi4's geometry decoder with its depth and camera heads, on the depth, the lens and the camera of streets; Find's map keeps the old brain
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from genpoint3d.model.data import STREET_MANY
from genpoint3d.model.object_reader import Camera, DepthMap
from genpoint3d.model.one_shape import AHEAD, EARLY, camera_off, depth_off, moments, pictures, rays_through, same_and_changing, shift_to_metres
from genpoint3d.model.pi4_layers import BLOCKS, STEPS, Pi4Extended
from genpoint3d.model.matches import PATCH

FIRST = 5
TERMS = "depth", "on movers", "lens", "camera"
WARMUP, AVERAGED = 5, 0.9


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi4, self.depth, self.camera = Pi4Extended(), DepthMap(), Camera()
        del self.pi4.camera, self.pi4.depth

    def forward(self, start, pictures):
        size = pictures.shape[2:]
        notes = self.pi4.geometry(start, BLOCKS.patch_positions(len(start), *[n // PATCH for n in size], start.device), STEPS)
        depth, rays, _ = self.depth(notes[:, FIRST:], pictures)
        return depth, rays, self.camera(notes[:, :FIRST], notes[:, FIRST:], size)


def street(folder, name, given):
    light = torch.load(folder / f"{name}.light.pt", mmap=True)
    b = {k: light[k].cuda() for k in ("depth", "on_mover", "true_cameras", "moving", "kinds")} | {k: light[k].cuda().long() for k in ("labels", "true_labels")}
    b["true_rays"], b["picture"] = rays_through(*[one.cuda() for one in light["true_lens"]], b["depth"].shape[1:]), pictures(name, given, slice(None), b["depth"].shape[1:])
    return b | {"start": torch.from_numpy(np.load(STREET_MANY / f"{name}.npz")["start"][moments(name, given)]).cuda()}


# one scale for the whole clip comes from the truth, as in the test
def said(model, b):
    depth, rays, poses = model(b["start"], b["picture"])
    shift = shift_to_metres(depth.detach(), b)
    return depth - shift, rays, torch.cat([torch.cat([poses[:, :3, :3], poses[:, :3, 3:] * (-shift).exp()], 2), poses[:, 3:]], 1)


@torch.no_grad()
def measured(model, folder, names, given):
    model.eval()
    rows = []
    for name in names:
        b = street(folder, name, given)
        depth, rays, poses = said(model, b)
        valid = b["depth"] > 0
        off = depth - torch.where(valid, b["depth"], 1).log()
        same, changing, there = same_and_changing(off, valid, b)
        there = there & b["moving"][:, None]
        close = lambda where: 100 * (off[where].abs() < 0.05).float().mean()
        rows.append([close(valid)[None], close(b["on_mover"])[None], 100 * same[there.any(1)], 100 * changing[there], (rays - b["true_rays"]).abs().mean()[None], camera_off(poses, b)[None]])
    model.train()
    whole = [torch.cat(one) for one in zip(*rows)]
    return ", ".join(f"{n} {v:.3f}" for n, v in zip(("depth %", "on movers %", "movers same %", "movers changing %", "lens", "camera"), [whole[0].mean(), whole[1].nanmean(), whole[2].median(), whole[3].median(), whole[4].mean(), whole[5].mean()]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--learn", type=Path, required=True); p.add_argument("--judge", type=Path, required=True); p.add_argument("--folder", type=Path, required=True, help="the streets as one_shape.py --save leaves them"); p.add_argument("--init", type=Path, required=True, help="weights of one_shape.py, for the depth and camera heads"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--every", type=int, default=250); p.add_argument("--together", type=int, default=2); p.add_argument("--given", type=int, default=6); p.add_argument("--lr", type=float, default=5e-6); p.add_argument("--heads-lr", type=float, default=3e-5); p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); args.out.mkdir(parents=True, exist_ok=True)
    learned, judged = [one.read_text().split() for one in (args.learn, args.judge)]
    model = Brain().cuda()
    kept = torch.load(args.init, map_location="cuda")
    for part in ("depth", "camera"):
        getattr(model, part).load_state_dict({k.removeprefix(f"{part}."): v for k, v in kept.items() if k.startswith(f"{part}.")})
    optimiser = torch.optim.AdamW([{"params": [*model.pi4.parameters()], "lr": args.lr}, {"params": [*model.depth.parameters(), *model.camera.parameters()], "lr": args.heads_lr}], weight_decay=0)
    warming, average = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda done: min(1, (done + 1) / WARMUP)), AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(AVERAGED))
    order, readers = iter([name for _ in range(1 + args.steps * args.together // len(learned)) for name in rng.permutation(learned)] + [learned[0]] * AHEAD), ThreadPoolExecutor(AHEAD)
    score = lambda step: print(f"step {step} judged: {measured(average.module, args.folder, judged, args.given)}\nstep {step} learned: {measured(average.module, args.folder, learned[:10], args.given)}", flush=True)
    score(0)
    waiting, terms, began = deque(readers.submit(street, args.folder, next(order), args.given) for _ in range(AHEAD)), [], time.time()
    for step in range(1, args.steps + 1):
        for _ in range(args.together):
            b = waiting.popleft().result(); waiting.append(readers.submit(street, args.folder, next(order), args.given))
            depth, rays, poses = said(model, b)
            off = torch.cat([depth_off(depth, rays, b), camera_off(poses, b)[None]])
            assert off.isfinite().all(), off
            (off.sum() / args.together).backward(); terms.append(off.detach())
        for part in (model.pi4, model.depth, model.camera):
            nn.utils.clip_grad_norm_(part.parameters(), 1.0)
        optimiser.step(); warming.step(); optimiser.zero_grad(); average.update_parameters(model)
        if step % 50 == 0:
            print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(TERMS, torch.stack(terms).mean(0).tolist())) + f" ({(time.time() - began) / step:.1f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); terms = []
        if step in EARLY or step % args.every == 0:
            torch.save(average.module.state_dict(), args.out / f"step{step}.pt"); score(step)


if __name__ == "__main__":
    main()
