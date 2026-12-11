"""Step 3.1: read a taught stage's weights into the shape layers."""

import torch


def load_stage(layers, file, averaged):
    saved = torch.load(file, map_location="cpu", weights_only=False)
    layers.stages[saved["stage"]].load_state_dict(saved["ema" if averaged else "weights"])
    return saved["stage"]
