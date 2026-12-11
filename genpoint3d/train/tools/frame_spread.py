import torch


def frame_spread(first: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = first.float()
    mean = first.mean(dim=(2, 3))
    return mean, (first - mean[:, :, None, None]).std(dim=(1, 2, 3)).clamp_min(1e-6)
