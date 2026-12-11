"""Step 3.1 fine-tune: the flow loss on fixed val bodies and noise."""

import torch

from genpoint3d.shape.learn.tools.flow_loss import flow_loss

VAL_SEED = 1234


@torch.no_grad()
def val_loss(layers, stage, val_batches, device):
    generator = torch.Generator(device).manual_seed(VAL_SEED)
    losses = [float(flow_loss(layers, stage, batch, generator, 0.0)) for batch in val_batches]
    return sum(losses) / len(losses)
