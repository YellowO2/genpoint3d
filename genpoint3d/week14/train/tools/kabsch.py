import torch

MIN_POSE_POINTS = 3


def kabsch(w: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> tuple:
    s = w.sum(-1)
    src, dst = src.expand(*w.shape, 3), dst.expand(*w.shape, 3)
    mean = lambda x: (w[..., None] * x).sum(-2) / s.clamp_min(1e-6)[..., None]
    ms, md = mean(src), mean(dst)
    H = torch.einsum("...k,...kx,...ky->...xy", w, src - ms[..., None, :], dst - md[..., None, :])
    U, _, Vh = torch.linalg.svd(H)
    V, Ut = Vh.transpose(-1, -2), U.transpose(-1, -2)
    flip = torch.ones_like(H[..., 0])
    flip[..., 2] = torch.linalg.det(V @ Ut).sign()
    return V @ torch.diag_embed(flip) @ Ut, ms, md, s


def turn_vector(R: torch.Tensor) -> torch.Tensor:
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    angle = torch.acos(cos)
    axis2 = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    scale = torch.where(angle > 1e-4, angle / (2 * torch.sin(angle)).clamp_min(1e-8), torch.full_like(angle, 0.5))
    return axis2 * scale[..., None]


def cross_matrix(r: torch.Tensor) -> torch.Tensor:
    x, y, z = r.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).view(*r.shape[:-1], 3, 3)


def turn_matrix(v: torch.Tensor) -> torch.Tensor:
    V = cross_matrix(v)
    angle = (v * v).sum(-1).add(1e-30).sqrt()[..., None, None]
    s, c = torch.sinc(angle / torch.pi), 0.5 * torch.sinc(angle / (2 * torch.pi)).pow(2)
    return torch.eye(3, dtype=v.dtype, device=v.device) + s * V + c * (V @ V)


def misfit(R: torch.Tensor, ms: torch.Tensor, md: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    a = src - ms[..., None, :]
    return ((R[..., None, :, :] @ a[..., None])[..., 0] + md[..., None, :] - dst).norm(dim=-1)


def robust_kabsch(w0: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, refits: int, fit=kabsch) -> tuple:
    R, ms, md, s = fit(w0, src, dst)
    w = w0
    for _ in range(refits):
        left = misfit(R, ms, md, src, dst).detach()
        typical = (w * left).sum(-1, keepdim=True) / s.clamp_min(1e-6)[..., None] + 1e-6
        w = w0 / (1 + (left / typical).pow(2))
        R, ms, md, s = fit(w, src, dst)
    return R, ms, md, s
