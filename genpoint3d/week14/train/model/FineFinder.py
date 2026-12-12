import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from genpoint3d.week14.train.model.BasicEncoder import STRIDE, BasicEncoder
from genpoint3d.week14.train.tools.frame_spread import frame_spread


class FineFinder(nn.Module):
    def __init__(self, neigh: int = 32, levels: int = 4, feat_dim: int = 128, chunk: int = 4096) -> None:
        super().__init__()
        self.neigh, self.levels, self.chunk = neigh, levels, chunk
        self.out_dim = 2 * levels * feat_dim
        self.fnet = BasicEncoder(feat_dim)
        self.in_norm = nn.LayerNorm(feat_dim)
        self.posenc_mlps = nn.ModuleList(_posenc_mlp(feat_dim) for _ in range(levels))
        self.transformers = nn.ModuleList(_NeighborTransformer(feat_dim) for _ in range(levels))
        self.prev_transformers = nn.ModuleList(_NeighborTransformer(feat_dim) for _ in range(levels))

    def copy_prev(self) -> None:
        self.prev_transformers.load_state_dict(self.transformers.state_dict())

    def _features(self, frames: torch.Tensor) -> torch.Tensor:
        x = frames.permute(0, 3, 1, 2).to(self.fnet.conv1.weight.dtype)
        return self.fnet(x / 127.5 - 1.0)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.stack([self._features(f) for f in frames])

    def replay(self, frames: torch.Tensor, fmap: torch.Tensor) -> None:
        if fmap.grad is None:
            return
        for f, g in zip(frames, fmap.grad):
            out = self._features(f)
            out.backward(g.to(out.dtype))

    def forward(self, fmap: torch.Tensor, fmap0: torch.Tensor, uv: torch.Tensor, uv0: torch.Tensor,
                xyz: torch.Tensor, xyz0: torch.Tensor, pos: torch.Tensor, pos0: torch.Tensor,
                query_t: torch.Tensor, ok: torch.Tensor, ok0: torch.Tensor) -> torch.Tensor:
        out = []
        N = uv.shape[2]
        room = max(1, self.chunk // (uv.shape[1] - 1))
        clips, points = max(1, room // N), min(N, room)
        for i in range(0, fmap.shape[0], clips):
            c = slice(i, i + clips)
            row = []
            for j in range(0, N, points):
                p = slice(j, j + points)
                part = (fmap[c], fmap0[c], uv[c, :, p], uv0[c, p], xyz[c], xyz0[c], pos[c, :, p], pos0[c, p],
                        query_t[c, p], ok[c], ok0[c])
                if torch.is_grad_enabled():
                    row.append(checkpoint(self._neighbourhoods, *part, use_reentrant=False))
                else:
                    row.append(self._neighbourhoods(*part))
            out.append(torch.cat(row, dim=2))
        return torch.cat(out)

    def _neighbourhoods(self, fmap: torch.Tensor, fmap0: torch.Tensor, uv: torch.Tensor,
                        uv0: torch.Tensor, xyz: torch.Tensor, xyz0: torch.Tensor, pos: torch.Tensor,
                        pos0: torch.Tensor, query_t: torch.Tensor, ok: torch.Tensor,
                        ok0: torch.Tensor) -> torch.Tensor:
        b, T, C, h, w = fmap.shape
        T -= 1
        N = pos.shape[2]
        size = uv0.new_tensor([w, h])
        q = (uv0 * size - 0.5 / STRIDE)
        mean, std = frame_spread(xyz0[:, 0])
        xyz = (xyz.float() - mean[:, None, :, None, None]) / std[:, None, None, None, None]
        xyz0 = (xyz0.float() - mean[:, None, :, None, None]) / std[:, None, None, None, None]
        pos = (pos.float() - mean[:, None, None]) / std[:, None, None, None]
        pos0 = (pos0.float() - mean[:, None]) / std[:, None, None]
        uv_b, pos_b, uv, pos = uv[:, :-1], pos[:, :-1], uv[:, 1:], pos[:, 1:]
        fmap, fmap0 = fmap * ok[:, :, None].to(fmap.dtype), fmap0 * ok0[:, :, None].to(fmap0.dtype)
        hide = lambda m, s: (F.avg_pool2d(m.float(), s, stride=s) < 1 if s > 1 else ~m).flatten(-2) * 1e6
        out, out_prev = [], []
        for lvl in range(self.levels):
            s = 2 ** lvl
            pool = lambda t: F.avg_pool2d(t, s, stride=s) if lvl else t
            f = pool(fmap.flatten(0, 1))
            hl, wl = f.shape[-2:]
            pick_xyz = lambda t: F.interpolate(t, size=(hl, wl), mode="nearest-exact")
            x = pick_xyz(xyz.flatten(0, 1))
            f_all = f.flatten(2).transpose(1, 2).reshape(b, T + 1, hl * wl, C)
            x_all = x.flatten(2).transpose(1, 2).reshape(b, T + 1, hl * wl, 3)
            f, x = f_all[:, 1:], x_all[:, 1:]
            far = hide(ok, s)
            k = min(self.neigh, hl * wl)
            with torch.no_grad():
                near = (torch.cdist(pos, x) + far[:, 1:, None]).topk(k, dim=-1, largest=False).indices
            pick = lambda t, i: t.gather(-2, i.flatten(-2)[..., None].expand(*i.shape[:-2], -1, t.shape[-1])
                                         ).unflatten(-2, i.shape[-2:])
            cur_f, cur_x = pick(f, near), pick(x, near)
            cur_seen = pick((far[:, 1:] == 0)[..., None].float(), near)
            at = (q - (s - 1) / 2) / s
            grid = 2 * at / at.new_tensor([wl - 1, hl - 1]) - 1

            Tq = fmap0.shape[1]
            f0 = pool(fmap0.flatten(0, 1))
            cells0 = f0.flatten(2).transpose(1, 2).reshape(b, Tq * hl * wl, C)
            x0 = pick_xyz(xyz0.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, Tq * hl * wl, 3)
            far0 = hide(ok0, s)
            mine = query_t[:, :, None] * (hl * wl) + torch.arange(hl * wl, device=pos.device)
            with torch.no_grad():
                apart = (x0.gather(1, mine.flatten(1)[..., None].expand(-1, -1, 3)).view(b, N, hl * wl, 3)
                         - pos0[:, :, None]).norm(dim=-1)
                apart = apart + far0.gather(1, query_t[:, :, None].expand(-1, -1, hl * wl))
                near0 = mine.gather(2, apart.topk(k, dim=-1, largest=False).indices)
            sup_f, sup_x = pick(cells0, near0), pick(x0, near0)
            sup_seen = pick((far0.flatten(1) == 0)[..., None].float(), near0)
            depth = 2 * query_t.float() / max(Tq - 1, 1) - 1
            where = torch.cat([grid, depth[..., None]], -1)[:, :, None, None]
            stack = f0.reshape(b, Tq, C, hl, wl).transpose(1, 2).float()
            own = F.grid_sample(stack, where, align_corners=True)[..., 0, 0].transpose(1, 2)
            sup_f = torch.cat([own[:, :, None].to(sup_f.dtype), sup_f], dim=2)
            sup_seen = torch.cat([torch.ones_like(sup_seen[:, :, :1]), sup_seen], 2)
            sup_f, cur_f = self.in_norm(sup_f), self.in_norm(cur_f)
            sup_off = torch.cat([torch.zeros_like(sup_x[:, :, :1]), sup_x - pos0[:, :, None]], dim=2)
            cur_off = cur_x - pos[:, :, :, None]
            enc = self.posenc_mlps[lvl]
            y = (cur_f + enc(_posenc(cur_off))) * cur_seen.to(cur_f.dtype)
            x = (sup_f + enc(_posenc(sup_off))) * sup_seen.to(sup_f.dtype)
            x = x[:, None].expand(b, T, *x.shape[1:]).flatten(0, 2)
            out.append(self.transformers[lvl](x, y.flatten(0, 2)).reshape(b, T, N, -1))
            out_prev.append(self._before(f_all[:, :-1], x_all[:, :-1], far[:, :-1], pick, uv_b, pos_b, hl, wl,
                                         s, enc, self.prev_transformers[lvl], y))
        return torch.cat(out + out_prev, dim=-1)

    def _before(self, f_b, x_b, far_b, pick, uv_b, pos_b, hl, wl, s, enc, transformer, y):
        b, T, P, C = f_b.shape
        N = pos_b.shape[2]
        k = min(self.neigh, P)
        with torch.no_grad():
            near = (torch.cdist(pos_b, x_b) + far_b[:, :, None]).topk(k, dim=-1, largest=False).indices
        sup_f, sup_x = pick(f_b, near), pick(x_b, near)
        sup_seen = pick((far_b == 0)[..., None].float(), near)
        at = (uv_b * uv_b.new_tensor([wl * s, hl * s]) - 0.5 / STRIDE - (s - 1) / 2) / s
        grid = 2 * at / at.new_tensor([wl - 1, hl - 1]) - 1
        maps = f_b.transpose(2, 3).reshape(b * T, C, hl, wl).float()
        own = F.grid_sample(maps, grid.flatten(0, 1)[:, :, None], align_corners=True)[..., 0]
        own = own.transpose(1, 2).reshape(b, T, N, 1, C)
        sup_f = self.in_norm(torch.cat([own.to(sup_f.dtype), sup_f], dim=3))
        sup_off = torch.cat([torch.zeros_like(sup_x[..., :1, :]), sup_x - pos_b[..., None, :]], dim=3)
        sup_seen = torch.cat([torch.ones_like(sup_seen[..., :1, :]), sup_seen], dim=3)
        sup = (sup_f + enc(_posenc(sup_off))) * sup_seen.to(sup_f.dtype)
        return transformer(sup.flatten(0, 2), y.flatten(0, 2)).reshape(b, T, N, -1)


def _posenc(x: torch.Tensor, lo: int = -2, hi: int = 14) -> torch.Tensor:
    scales = 2.0 ** torch.arange(lo, hi, device=x.device, dtype=x.dtype)
    xb = (x[..., None, :] * scales[:, None]).flatten(-2)
    return torch.cat([x, torch.sin(torch.cat([xb, xb + 0.5 * torch.pi], dim=-1))], dim=-1)


def _posenc_mlp(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(99), nn.Linear(99, 128), nn.GELU(), nn.Linear(128, 128),
                         nn.GELU(), nn.Linear(128, dim), nn.GELU(), nn.LayerNorm(dim))


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 1, head_dim: int = 128, qkv_bias: bool = False) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.to_q = nn.Linear(dim, heads * head_dim, bias=qkv_bias)
        self.to_kv = nn.Linear(dim, 2 * heads * head_dim, bias=qkv_bias)
        self.to_out = nn.Linear(heads * head_dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, N1, _ = x.shape
        split = lambda t: t.reshape(B, t.shape[1], self.heads, self.head_dim).transpose(1, 2)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(split(self.to_q(x)), split(k), split(v))
        return self.to_out(out.transpose(1, 2).reshape(B, N1, -1))


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 1.0, heads: int = 1, head_dim: int = 128) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_context = nn.LayerNorm(dim)
        self.cross_attn = _Attention(dim, heads, head_dim, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = x + self.cross_attn(self.norm1(x), self.norm_context(context))
        return x + self.mlp(self.norm2(x))


class _NeighborTransformer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.output_token_1 = nn.Parameter(torch.randn(1, dim))
        self.output_token_2 = nn.Parameter(torch.randn(1, dim))
        self.xblock1_2 = _CrossAttnBlock(dim)
        self.xblock2_1 = _CrossAttnBlock(dim)
        self.aggr1 = _Attention(dim)
        self.aggr2 = _Attention(dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        new_x, new_y = self.xblock1_2(x, y), self.xblock2_1(y, x)
        t1 = self.output_token_1[None].expand(x.shape[0], -1, -1)
        t2 = self.output_token_2[None].expand(x.shape[0], -1, -1)
        return (self.aggr1(t1, new_x) + self.aggr2(t2, new_y))[:, 0]
