"""Step 3.1 fine-tune: 3D-Fixer's flow-matching loss on one batch."""

import torch
import torch.nn.functional as F

from genpoint3d.external.fixer.ShapeLayers import SIGMA_MIN

T_MEAN, T_STD = 1.0, 1.0


def flow_loss(layers, stage, batch, generator, drop_share):
    device = generator.device
    target = layers.encode(batch["target"].to(device))
    cond = layers.conditions(batch, device)
    count = len(target)
    noise = torch.randn(target.shape, generator=generator, device=device)
    t = torch.sigmoid(torch.randn(count, generator=generator, device=device) * T_STD + T_MEAN)
    keep = (torch.rand(count, generator=generator, device=device) >= drop_share).float()
    cond = {k: v * keep.view(-1, *[1] * (v.ndim - 1)) for k, v in cond.items()}
    spread = t.view(-1, 1, 1, 1, 1)
    x_t = (1 - spread) * target + (SIGMA_MIN + (1 - SIGMA_MIN) * spread) * noise
    return {"flow": F.mse_loss(layers.velocity(stage, x_t, t, cond), (1 - SIGMA_MIN) * noise - target)}
