"""Step 3.1 fine-tune: 3D-Fixer's AdamW, adaptive clip and EMA."""

import torch
from threeDFixer.utils.grad_clip_utils import AdaptiveGradClipper

EMA_RATE, MAX_NORM, CLIP_PERCENTILE = 0.9999, 1.0, 95
NEW_PART, NEW_PART_GAIN = "look", 100


class Optimiser:
    def __init__(self, stage_layers, rate):
        named = [(n, p) for n, p in stage_layers.named_parameters() if p.requires_grad]
        self.params = [p for _, p in named]
        new = [p for n, p in named if NEW_PART in n.split(".")]
        groups = [{"params": [p for n, p in named if NEW_PART not in n.split(".")]}] + ([{"params": new, "lr": rate * NEW_PART_GAIN}] if new else [])
        self.adam = torch.optim.AdamW(groups, lr=rate, weight_decay=0.0)
        self.scaler = torch.cuda.amp.GradScaler()
        self.clipper = AdaptiveGradClipper(max_norm=MAX_NORM, clip_percentile=CLIP_PERCENTILE)
        self.ema = [p.detach().clone() for p in self.params]

    def step(self, loss):
        self.adam.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.adam)
        norm = float(self.clipper(self.params))
        self.scaler.step(self.adam)
        self.scaler.update()
        with torch.no_grad():
            for average, param in zip(self.ema, self.params):
                average.lerp_(param, 1 - EMA_RATE)
        return norm
