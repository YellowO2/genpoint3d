"""Step 2, look: each body sees its mask's depth points in the frame where play put it, and the pose its appearance
and shape were fitted to (fit_and_play's measure); it keeps a memory, and corrects its pose, speed and the
acceleration of the next play. At the start it takes the measure as fit and play does."""

import torch
from torch import nn

WIDTH = 128
MOVE, TURN, SPEED, SPIN, ACCELERATION, SPIN_ACCELERATION = 0.02, 0.05, 0.2, 1.0, 2.0, 10.0
TRUST = 4.0
MEASURE = 15


class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.memory = nn.GRUCell(WIDTH + 8 + MEASURE, WIDTH)
        self.out = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 20))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("scale", torch.tensor([MOVE] * 3 + [TURN] * 3 + [SPEED] * 3 + [SPIN] * 3 + [ACCELERATION] * 3 + [SPIN_ACCELERATION] * 3))

    def forward(self, local, real, seen, speed, spin, measure, memory):
        each = self.points(local).masked_fill(~real[..., None], float("-inf")).amax(1)
        each = torch.where(seen[:, None], each, torch.zeros_like(each))
        count = real.sum(1, keepdim=True).float().add(1).log()
        memory = self.memory(torch.cat([each, seen[:, None].float(), count, speed, spin, measure], -1), memory)
        out = self.out(memory)
        trust = torch.sigmoid(out[:, 18:] + TRUST)
        return (out[:, :18] * self.scale).split(3, -1), trust, memory
