import torch
import torch.nn.functional as F


def visible_target(vis: torch.Tensor, imaged: torch.Tensor) -> torch.Tensor:
    return vis & imaged


def visibility_error(logits: torch.Tensor, target: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    w = points[:, None].expand_as(bce).float()
    return (bce * w).sum() / w.sum().clamp(min=1)
