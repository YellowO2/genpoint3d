import torch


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
