import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.tracker.layers import posenc

STRIDE = 4


def frame_spread(first):
    first = first.float()
    mean = first.mean(dim=(2, 3))
    return mean, (first - mean[:, :, None, None]).std(dim=(1, 2, 3)).clamp_min(1e-6)


def pick(t, i):
    return t.gather(-2, i.flatten(-2)[..., None].expand(*i.shape[:-2], -1, t.shape[-1])).unflatten(-2, i.shape[-2:])


class FineFinder(nn.Module):
    def __init__(self, neigh=32, levels=4, feat_dim=128, chunk=4096):
        super().__init__()
        self.neigh, self.levels, self.chunk = neigh, levels, chunk
        self.out_dim = 2 * levels * feat_dim
        self.fnet = BasicEncoder(feat_dim)
        self.in_norm = nn.LayerNorm(feat_dim)
        self.posenc_mlps = nn.ModuleList(posenc_mlp(feat_dim) for _ in range(levels))
        self.transformers = nn.ModuleList(NeighbourTransformer(feat_dim) for _ in range(levels))
        self.prev_transformers = nn.ModuleList(NeighbourTransformer(feat_dim) for _ in range(levels))

    def features(self, frames):
        return self.fnet(frames.permute(0, 3, 1, 2).to(self.fnet.conv1.weight.dtype) / 127.5 - 1.0)

    @torch.no_grad()
    def encode(self, frames):
        return torch.stack([self.features(f) for f in frames])

    def replay(self, frames, fmap):
        for f, g in zip(frames, fmap.grad):
            out = self.features(f)
            out.backward(g.to(out.dtype))

    def forward(self, fmap, xyz, uv, uv0, pos, pos0, query_t, fmap0, xyz0):
        B, T, N = pos.shape[:3]
        points = max(1, self.chunk // T)
        out = []
        for b in range(B):
            row = []
            for j in range(0, N, points):
                p = slice(j, j + points)
                part = (fmap[b:b + 1], xyz[b:b + 1], uv[b:b + 1, :, p], uv0[b:b + 1, p], pos[b:b + 1, :, p],
                        pos0[b:b + 1, p], query_t[b:b + 1, p], fmap0[b:b + 1], xyz0[b:b + 1])
                row.append(checkpoint(self.neighbourhoods, *part, use_reentrant=False) if torch.is_grad_enabled()
                           else self.neighbourhoods(*part))
            out.append(torch.cat(row, dim=2))
        return torch.cat(out)

    def neighbourhoods(self, fmap, xyz, uv, uv0, pos, pos0, query_t, fmap0, xyz0):
        b, T, C, h, w = fmap.shape
        T0 = fmap0.shape[1]
        N = pos.shape[2]
        mean, std = frame_spread(xyz0[:, 0])
        xyz = (xyz.float() - mean[:, None, :, None, None]) / std[:, None, None, None, None]
        xyz0 = (xyz0.float() - mean[:, None, :, None, None]) / std[:, None, None, None, None]
        pos = (pos.float() - mean[:, None, None]) / std[:, None, None, None]
        pos0 = (pos0.float() - mean[:, None]) / std[:, None, None]
        q = uv0 * uv0.new_tensor([w, h]) - 0.5 / STRIDE
        out, out_prev = [], []
        for lvl in range(self.levels):
            s = 2 ** lvl
            pooled = F.avg_pool2d(fmap.flatten(0, 1), s, stride=s) if lvl else fmap.flatten(0, 1)
            pooled0 = F.avg_pool2d(fmap0.flatten(0, 1), s, stride=s) if lvl else fmap0.flatten(0, 1)
            hl, wl = pooled.shape[-2:]
            f = pooled.flatten(2).transpose(1, 2).reshape(b, T, hl * wl, C)
            x = F.interpolate(xyz.flatten(0, 1), size=(hl, wl), mode="nearest-exact").flatten(2).transpose(1, 2)
            x = x.reshape(b, T, hl * wl, 3)
            x0 = F.interpolate(xyz0.flatten(0, 1), size=(hl, wl), mode="nearest-exact").flatten(2).transpose(1, 2)
            k = min(self.neigh, hl * wl)
            enc = self.posenc_mlps[lvl]

            with torch.no_grad():
                near = torch.cdist(pos, x).topk(k, dim=-1, largest=False).indices
            cur_f, cur_x = self.in_norm(pick(f, near)), pick(x, near)
            y = cur_f + enc(posenc(cur_x - pos[:, :, :, None]))

            mine = query_t[:, :, None] * (hl * wl) + torch.arange(hl * wl, device=pos.device)
            cells0 = pooled0.flatten(2).transpose(1, 2).reshape(b, T0 * hl * wl, C)
            x0 = x0.reshape(b, T0 * hl * wl, 3)
            with torch.no_grad():
                apart = (x0.gather(1, mine.flatten(1)[..., None].expand(-1, -1, 3)).view(b, N, hl * wl, 3)
                         - pos0[:, :, None]).norm(dim=-1)
                near0 = mine.gather(2, apart.topk(k, dim=-1, largest=False).indices)
            sup_f, sup_x = pick(cells0, near0), pick(x0, near0)
            at = (q - (s - 1) / 2) / s
            grid = 2 * at / at.new_tensor([wl - 1, hl - 1]) - 1
            depth = 2 * query_t.float() / max(T0 - 1, 1) - 1
            where = torch.cat([grid, depth[..., None]], -1)[:, :, None, None]
            stack = pooled0.reshape(b, T0, C, hl, wl).transpose(1, 2).float()
            own = F.grid_sample(stack, where, align_corners=True)[..., 0, 0].transpose(1, 2)
            sup_f = self.in_norm(torch.cat([own[:, :, None].to(sup_f.dtype), sup_f], dim=2))
            sup_off = torch.cat([torch.zeros_like(sup_x[:, :, :1]), sup_x - pos0[:, :, None]], dim=2)
            sup = sup_f + enc(posenc(sup_off))
            sup = sup[:, None].expand(b, T, *sup.shape[1:]).flatten(0, 2)
            out.append(self.transformers[lvl](sup, y.flatten(0, 2)).reshape(b, T, N, -1))

            prev = self.before(f[:, :-1], x[:, :-1], uv[:, :-1], pos[:, :-1], hl, wl, s, enc,
                               self.prev_transformers[lvl], y[:, 1:])
            out_prev.append(torch.cat([torch.zeros_like(prev[:, :1]), prev], 1))
        return torch.cat(out + out_prev, dim=-1)

    def before(self, f_b, x_b, uv_b, pos_b, hl, wl, s, enc, transformer, y):
        b, T, P, C = f_b.shape
        N = pos_b.shape[2]
        with torch.no_grad():
            near = torch.cdist(pos_b, x_b).topk(min(self.neigh, P), dim=-1, largest=False).indices
        sup_f, sup_x = pick(f_b, near), pick(x_b, near)
        at = (uv_b * uv_b.new_tensor([wl * s, hl * s]) - 0.5 / STRIDE - (s - 1) / 2) / s
        grid = 2 * at / at.new_tensor([wl - 1, hl - 1]) - 1
        maps = f_b.transpose(2, 3).reshape(b * T, C, hl, wl).float()
        own = F.grid_sample(maps, grid.flatten(0, 1)[:, :, None], align_corners=True)[..., 0]
        own = own.transpose(1, 2).reshape(b, T, N, 1, C)
        sup_f = self.in_norm(torch.cat([own.to(sup_f.dtype), sup_f], dim=3))
        sup_off = torch.cat([torch.zeros_like(sup_x[..., :1, :]), sup_x - pos_b[..., None, :]], dim=3)
        sup = sup_f + enc(posenc(sup_off))
        return transformer(sup.flatten(0, 2), y.flatten(0, 2)).reshape(b, T, N, -1)


def posenc_mlp(dim):
    return nn.Sequential(nn.LayerNorm(99), nn.Linear(99, 128), nn.GELU(), nn.Linear(128, 128),
                         nn.GELU(), nn.Linear(128, dim), nn.GELU(), nn.LayerNorm(dim))


class PlainAttention(nn.Module):
    def __init__(self, dim, heads=1, head_dim=128, qkv_bias=False):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.to_q = nn.Linear(dim, heads * head_dim, bias=qkv_bias)
        self.to_kv = nn.Linear(dim, 2 * heads * head_dim, bias=qkv_bias)
        self.to_out = nn.Linear(heads * head_dim, dim)

    def forward(self, x, context):
        B, N1, _ = x.shape
        split = lambda t: t.reshape(B, t.shape[1], self.heads, self.head_dim).transpose(1, 2)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(split(self.to_q(x)), split(k), split(v))
        return self.to_out(out.transpose(1, 2).reshape(B, N1, -1))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class CrossAttnBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_context = nn.LayerNorm(dim)
        self.cross_attn = PlainAttention(dim, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, dim)

    def forward(self, x, context):
        x = x + self.cross_attn(self.norm1(x), self.norm_context(context))
        return x + self.mlp(self.norm2(x))


class NeighbourTransformer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.output_token_1 = nn.Parameter(torch.randn(1, dim))
        self.output_token_2 = nn.Parameter(torch.randn(1, dim))
        self.xblock1_2 = CrossAttnBlock(dim)
        self.xblock2_1 = CrossAttnBlock(dim)
        self.aggr1 = PlainAttention(dim)
        self.aggr2 = PlainAttention(dim)

    def forward(self, x, y):
        new_x, new_y = self.xblock1_2(x, y), self.xblock2_1(y, x)
        t1 = self.output_token_1[None].expand(x.shape[0], -1, -1)
        t2 = self.output_token_2[None].expand(x.shape[0], -1, -1)
        return (self.aggr1(t1, new_x) + self.aggr2(t2, new_y))[:, 0]


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.norm1 = nn.InstanceNorm2d(planes)
        self.norm2 = nn.InstanceNorm2d(planes)
        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(nn.Conv2d(in_planes, planes, 1, stride=stride), nn.InstanceNorm2d(planes))

    def forward(self, x):
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.relu(self.norm2(self.conv2(y)))
        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(x + y)


class BasicEncoder(nn.Module):
    def __init__(self, output_dim=128):
        super().__init__()
        self.in_planes = output_dim // 2
        self.norm1 = nn.InstanceNorm2d(self.in_planes)
        self.norm2 = nn.InstanceNorm2d(output_dim * 2)
        self.conv1 = nn.Conv2d(3, self.in_planes, 7, stride=2, padding=3)
        self.relu1 = nn.ReLU(inplace=True)
        self.layer1 = self.make_layer(output_dim // 2, stride=1)
        self.layer2 = self.make_layer(output_dim // 4 * 3, stride=2)
        self.layer3 = self.make_layer(output_dim, stride=2)
        self.layer4 = self.make_layer(output_dim, stride=2)
        self.conv2 = nn.Conv2d(output_dim * 3 + output_dim // 4, output_dim * 2, 3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(output_dim * 2, output_dim, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def make_layer(self, dim, stride):
        layers = (ResidualBlock(self.in_planes, dim, stride), ResidualBlock(dim, dim))
        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x):
        size = (x.shape[-2] // STRIDE, x.shape[-1] // STRIDE)
        x = self.relu1(self.norm1(self.conv1(x)))
        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)
        d = self.layer4(c)
        up = lambda t: F.interpolate(t, size, mode="bilinear", align_corners=True)
        x = self.conv2(torch.cat([up(a), up(b), up(c), up(d)], dim=1))
        return self.conv3(self.relu2(self.norm2(x)))
