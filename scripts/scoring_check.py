import os
import sys

import torch

from genpoint3d.data.clips import split, stream
from genpoint3d.evaluate.score import scored, summary
from genpoint3d.model.tracker.data import scene
from genpoint3d.model.tracker.train import INPUT, MODE, Model

root = os.path.expanduser("~/scratch")
val = split(root, "val")[:10]
model = Model(root=root)
model.net.load_state_dict(torch.load(sys.argv[1], map_location=model.device), strict=False)
print("model poses:", {k: round(v[0], 4) for k, v in summary([scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)]).items()}, flush=True)


def true_rollout(*inputs):
    s = scene(true_rollout.name)
    return {"rotation": s["rotations"][None], "position": s["centres"][None]}


model.net.rollout = true_rollout
results = []
for clip, truth in stream(val, INPUT, MODE):
    true_rollout.name = clip.name
    results.append(scored(model, clip, truth, INPUT, False))
print("true poses:", {k: round(v[0], 4) for k, v in summary(results).items()}, flush=True)
