import torch

SAME = 0.5


def likeness(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 2 * torch.sigmoid(-(a - b).pow(2).sum(-1))
