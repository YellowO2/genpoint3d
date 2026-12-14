import argparse

import torch

from genpoint3d.data.clips import split, stream
from genpoint3d.evaluate.score import scored, summary, table
from genpoint3d.model.tracker import network
from genpoint3d.model.tracker.train import INPUT, MODE, Model

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--val-clips", type=int, default=10)
args = p.parse_args()

weights = torch.load(args.model, map_location="cpu")
model = Model(len(weights["round_code"]), True if any(k.startswith("encoder.") for k in weights) else None, root=args.data)
model.net.load_state_dict(weights)
print("where-step input layer weight norms:", [round(layer.weight.norm().item(), 3) for layer in model.net.match_in],
      "cell input layer:", round(model.net.cell_proj.weight.norm().item(), 3), flush=True)
intact = network.Tracker.match


def shuffled(self, *inputs):
    x = intact(self, *inputs)
    flat = x.flatten(0, -2)
    return flat[torch.randperm(len(flat), device=x.device)].view_as(x)


def zeroed(self, *inputs):
    return torch.zeros_like(intact(self, *inputs))


val = split(args.data, "val")[:args.val_clips]
rows = {}
for name, match in (("intact", intact), ("shuffled", shuffled), ("zeroed", zeroed)):
    network.Tracker.match = match
    torch.manual_seed(0)
    rows[name] = summary([scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)])
    print(table({name: rows[name]}), flush=True)
print(table(rows))
