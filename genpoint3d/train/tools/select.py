import torch


def cell_centres(h: int, w: int, device) -> torch.Tensor:
    v = (torch.arange(h, device=device, dtype=torch.float32) + 0.125) / h
    u = (torch.arange(w, device=device, dtype=torch.float32) + 0.125) / w
    return torch.stack(torch.meshgrid(u, v, indexing="xy"), dim=-1).reshape(-1, 2)


def cell_of(uv: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return (uv[..., 1] * h).long().clamp(0, h - 1) * w + (uv[..., 0] * w).long().clamp(0, w - 1)


def in_frame(uv: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return (uv >= 0).all(-1) & (uv < 1).all(-1) & (z > 0)


def drawn_at(uv: torch.Tensor, z: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cell = cell_of(uv, *depth.shape[-2:])
    return cell, in_frame(uv, z), depth.flatten(-2).gather(-1, cell)
