"""Step 3.1 fine-tune: the flow loss on fixed val bodies and noise."""

import torch

VAL_SEED = 1234


@torch.no_grad()
def val_loss(layers, stage, val_batches, device, loss_of):
    generator = torch.Generator(device).manual_seed(VAL_SEED)
    losses = [float(loss_of(layers, stage, batch, generator, 0.0)) for batch in val_batches]
    return sum(losses) / len(losses)
