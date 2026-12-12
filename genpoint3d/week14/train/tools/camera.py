import torch


def image_projection(intrinsics: torch.Tensor, extrinsics: torch.Tensor, hw: torch.Tensor,
                     scale: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    K = intrinsics.float().clone()
    K[..., 0, :] /= hw[:, 1, None, None].float()
    K[..., 1, :] /= hw[:, 0, None, None].float()
    A = K @ extrinsics.float()[..., :3, :]
    lin = A[..., :3] * scale.float()[:, None, None, None]
    off = A[..., :3] @ mean.float()[:, None, :, None] + A[..., 3:]
    return torch.cat([lin, off], dim=-1)


def project(pos: torch.Tensor, proj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.einsum("btij,btnj->btni", proj[..., :3], pos) + proj[:, :, None, :, 3]
    z = q[..., 2]
    uv = q[..., :2] / z.clamp_min(1e-4)[..., None]
    return uv.clamp(-1.0, 2.0), z


def unproject(uv: torch.Tensor, z: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    q = torch.cat([uv * z[..., None], z[..., None]], dim=-1).double()
    inv = torch.linalg.inv(proj[..., :3].double())
    pos = torch.einsum("btij,btnj->btni", inv, q - proj[:, :, None, :, 3].double())
    return pos.to(uv.dtype)


def to_pixels(cam: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    fx, fy = intrinsics[..., 0, 0], intrinsics[..., 1, 1]
    cx, cy = intrinsics[..., 0, 2], intrinsics[..., 1, 2]
    z = cam[..., 2].abs().clamp(min=1e-6)
    return torch.stack([fx[..., None] * cam[..., 0] / z + cx[..., None],
                        fy[..., None] * cam[..., 1] / z + cy[..., None]], dim=-1)
