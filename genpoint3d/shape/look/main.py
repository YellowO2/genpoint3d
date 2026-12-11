"""Step 3 look: one pass of the fine stage on a body's carried shape and its new frame, giving the shape's velocity and the pose head's corrections."""

import torch
import torch.nn.functional as F
from torch import nn

from genpoint3d.shape.learn.tools.flow_loss import T_MEAN, T_STD
from genpoint3d.shape.ShapeLayers import CHANNELS, SIGMA_MIN

LOOK_T = 0.1
OUT = 6 + 3 + 3 + 3 + 1
DINO_CHANNELS = 1024


class LookHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_sight = nn.Parameter(torch.zeros(DINO_CHANNELS))
        self.pose = nn.Sequential(nn.Linear(CHANNELS, CHANNELS), nn.SiLU(), nn.Linear(CHANNELS, OUT))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)

    def forward(self, tokens):
        out = self.pose(tokens.mean(1))
        return {"turn": turn_of(out[:, :6]), "move": out[:, 6:9], "speed": out[:, 9:12], "spin": out[:, 12:15], "visible": out[:, 15]}


def turn_of(six):
    a = six[:, :3] + six.new_tensor([1.0, 0.0, 0.0])
    b = six[:, 3:] + six.new_tensor([0.0, 1.0, 0.0])
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def turn_distance(R, true_R):
    cos = ((R.transpose(-1, -2) @ true_R).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))


def attach(layers, first_sight, sees_latent):
    head = LookHead().to(next(layers.decoder.parameters()).device)
    head.first_sight.requires_grad_(first_sight)
    layers.stages["fine"].look = head
    if sees_latent:
        layers.stages["fine"].see_latent()


def look_start(latent, generator):
    noise = torch.randn(latent.shape, generator=generator, device=latent.device)
    return (1 - LOOK_T / 2) * latent + (SIGMA_MIN + (1 - SIGMA_MIN) * LOOK_T / 2) * noise, torch.full((len(latent),), LOOK_T / 2, device=latent.device)


def look_conditions(layers, batch, device, first_sight):
    cond = layers.conditions(batch, device)
    if first_sight:
        rgb, alpha = batch["first"].to(device).split([3, 1], 1)
        with torch.no_grad():
            whole, shape = layers.image.dino_tokens(torch.cat([rgb, alpha.repeat(1, 3, 1, 1)])).chunk(2)
        cond["instance"] = torch.cat([cond["instance"], torch.cat([whole, shape], 1) + layers.stages["fine"].look.first_sight], 1)
    return cond


def looked(layers, x_t, t, cond):
    tokens = []
    handle = layers.flow.out_layer.register_forward_pre_hook(lambda module, args: tokens.append(args[0]))
    velocity = layers.velocity("fine", x_t, t, cond)
    handle.remove()
    return velocity, layers.stages["fine"].look(tokens[0].float())


def look_losses(layers, batch, generator, drop_share, first_sight):
    device = generator.device
    target = layers.encode(batch["target"].to(device))
    cond = look_conditions(layers, batch, device, first_sight)
    look = batch["look"].to(device)
    count = len(target)
    noise = torch.randn(target.shape, generator=generator, device=device)
    found_t = torch.sigmoid(torch.randn(count, generator=generator, device=device) * T_STD + T_MEAN)
    t = torch.where(look > 0, torch.rand(count, generator=generator, device=device) * LOOK_T, found_t)
    keep = ((torch.rand(count, generator=generator, device=device) >= drop_share) | (look > 0)).float()
    cond = {k: v * keep.view(-1, *[1] * (v.ndim - 1)) for k, v in cond.items()}
    spread = t.view(-1, 1, 1, 1, 1)
    x_t = (1 - spread) * target + (SIGMA_MIN + (1 - SIGMA_MIN) * spread) * noise
    velocity, out = looked(layers, x_t, t, cond)
    weight = look / look.sum().clamp(min=1)
    per = lambda error: (error * weight).sum()
    return {"flow": F.mse_loss(velocity, (1 - SIGMA_MIN) * noise - target),
            "turn": per(turn_distance(out["turn"], batch["turn"].to(device))),
            "move": per((out["move"] - batch["move"].to(device)).abs().mean(-1)),
            "speed": per((out["speed"] - batch["speed"].to(device)).abs().mean(-1)),
            "spin": per((out["spin"] - batch["spin"].to(device)).abs().mean(-1)),
            "visible": per(F.binary_cross_entropy_with_logits(out["visible"], batch["visible"].to(device), reduction="none"))}


def look_loss(layers, stage, batch, generator, drop_share, first_sight):
    return sum(look_losses(layers, batch, generator, drop_share, first_sight).values())
