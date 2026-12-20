# build's denoiser 1, the cells: TRELLIS.2's structure flow (frozen) samples the cube's 16³ structure code, the frames' evidence added to its input tokens by a small branch that starts at zero; TRELLIS's structure decoder turns the code into the 64³ cells that hold surface
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

import trellis2.models as models
from genpoint3d.inputs.trellis_cubes import CKPTS
from genpoint3d.model.fourd.build import EVIDENCE, Clip, Targets, drawn, inputs, key, made_keys, objects, prefix, val_clips
from genpoint3d.model.fourd.data import movi_clips

STRUCTURE = "microsoft/TRELLIS-image-large/ckpts/ss_"
SIGMA, STEPS, RESCALE = 1e-5, 12, 5.0
BATCH = 2
VAL = 32


class Evidence(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Sequential(nn.Conv3d(EVIDENCE, 64, 2, stride=2), nn.GELU(), nn.Conv3d(64, 256, 2, stride=2), nn.GELU(),
                                  nn.Conv3d(256, 256, 3, padding=1), nn.GELU())
        self.out = nn.Linear(256, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, evidence):
        return self.out(self.down(evidence).flatten(2).transpose(1, 2))


class Given(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer, self.added = layer, None

    def forward(self, x):
        return self.layer(x) + self.added.to(x.dtype)


class Structure:
    def __init__(self):
        self.flow = models.from_pretrained(CKPTS + "ss_flow_img_dit_1_3B_64_bf16").eval().cuda()
        self.flow.requires_grad_(False)
        for block in self.flow.blocks:
            block.use_checkpoint = True
        self.flow.input_layer = Given(self.flow.input_layer)
        self.encoder = models.from_pretrained(STRUCTURE + "enc_conv3d_16l8_fp16").eval().cuda()
        self.decoder = models.from_pretrained(STRUCTURE + "dec_conv3d_16l8_fp16").eval().cuda()
        self.cond = torch.zeros(1, 1, 1024, device="cuda")
        self.codes = {}

    @torch.no_grad()
    def code(self, filled, names):
        missing = [i for i, n in enumerate(names) if n not in self.codes]
        if missing:
            for i, z in zip(missing, self.encoder(filled[missing][:, None].float())):
                self.codes[names[i]] = z
        return torch.stack([self.codes[n] for n in names])

    def velocity(self, branch, evidence, x, t):
        self.flow.input_layer.added = branch(evidence)
        return self.flow(x, 1000 * t, self.cond.expand(len(x), -1, -1)).float()

    @torch.no_grad()
    def sampled(self, branch, evidence, start=None, noise=1.0, steps=STEPS):
        x = torch.randn(len(evidence), self.flow.in_channels, *[self.flow.resolution] * 3, device="cuda")
        times = np.linspace(1, 0, steps + 1)
        times = RESCALE * times / (1 + (RESCALE - 1) * times)
        times = np.concatenate([[noise], times[times < noise]])
        if start is not None:
            x = (1 - noise) * start + (SIGMA + (1 - SIGMA) * noise) * x
        for now, then in zip(times[:-1], times[1:]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = self.velocity(branch, evidence, x, torch.full((len(x),), now, device="cuda"))
            x = x - (now - then) * v
        return self.decoder(x)[:, 0] > 0


def loss(structure, branch, chosen, targets):
    evidence, _ = inputs(chosen, targets)
    filled, _, _ = targets.dense([(c, b) for c, b, _ in chosen])
    z = structure.code(filled, [key(c, b, targets.boxes) for c, b, _ in chosen])
    t = torch.sigmoid(torch.randn(len(chosen), device="cuda") + 1.0)
    noise = torch.randn_like(z)
    at = t[:, None, None, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = structure.velocity(branch, evidence, (1 - at) * z + (SIGMA + (1 - SIGMA) * at) * noise, t)
    return F.mse_loss(v, (1 - SIGMA) * noise - z)


@torch.no_grad()
def checked(structure, branch, val, targets, frames=24):
    rows = []
    for i in range(0, len(val), BATCH):
        chosen = [(c, b, prefix(c, b, frames)) for c, b in val[i:i + BATCH]]
        evidence, _ = inputs(chosen, targets)
        filled, _, _ = targets.dense([(c, b) for c, b, _ in chosen])
        made, true = structure.sampled(branch, evidence), filled > 0
        both = (made & true).sum((1, 2, 3)).float()
        rows += torch.stack([both / (made | true).sum((1, 2, 3)).clamp(min=1), both / made.sum((1, 2, 3)).clamp(min=1), both / true.sum((1, 2, 3)).clamp(min=1)], 1).tolist()
    return np.mean(rows, 0)


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    held_out = val_clips(args.data)
    train_clips = [Clip(n, args.data) for n in movi_clips()]
    have = made_keys("true")
    taught = objects(train_clips, have, "true", {a for c in held_out for a in c.assets})
    val = objects(held_out, have, "true")[:VAL]
    targets = Targets("true", taught + val)
    structure = Structure()
    branch = Evidence(structure.flow.model_channels).cuda()
    optimiser = torch.optim.AdamW(branch.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    print(f"{len(taught)} train objects, {len(val)} val objects, branch {sum(x.numel() for x in branch.parameters()) / 1e6:.1f}M weights", flush=True)
    iou, precision, recall = checked(structure, branch, val, targets)
    print(f"step 0 val cells at 24 frames IoU / precision / recall {iou:.3f} / {precision:.3f} / {recall:.3f}", flush=True)
    rng, seen, began, best = np.random.default_rng(0), [], time.time(), -1.0
    for step in range(1, args.steps + 1):
        each = loss(structure, branch, drawn(taught, BATCH, rng), targets)
        optimiser.zero_grad()
        each.backward()
        torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        seen.append(each.item())
        if step % args.every == 0:
            branch.eval()
            iou, precision, recall = checked(structure, branch, val, targets)
            branch.train()
            print(f"step {step} ({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB) train loss {np.mean(seen):.4f}; val cells at 24 frames IoU / precision / recall {iou:.3f} / {precision:.3f} / {recall:.3f}", flush=True)
            seen = []
            if iou > best:
                best = iou
                torch.save({"branch": branch.state_dict(), "step": step}, args.out / "cells_best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-4)
    train(p.parse_args())
