import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from pi4.models.heads.point import PointHead
from pi4.models.layers import feature_pyramid

ROOT, OUT, SIDE = Path.home() / "scratch/cache/front_back", Path.home() / "outputs/front_back", 384
ARMS = dict(usual=(0, 0, 0), usual_normals=(0, 1, 0), apart=(1, 0, 0), apart_normals=(1, 1, 0), long=(1, 1, 0), long_doubt=(1, 1, 1))
SURE_SHAPE, SURE_PLACE = .02, .08
BATCH, NORMALS, BACK, THINGS = 8, .1, .5, 24
load = lambda name: np.load(ROOT / f"{name}.npy", mmap_mode="r")
notes, told, front, back = map(load, ("notes", "told", "front", "back"))
meta = np.load(ROOT / "info.npz", allow_pickle=True)
info, lens, first_test = meta["info"], torch.tensor(meta["lens"], device="cuda").float(), int(meta["first_test"])
across = torch.arange(SIDE, device="cuda") + .5 - SIDE / 2


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        head = PointHead()
        head.load_state_dict(torch.load(ROOT / "point_head.pt", map_location="cpu"))
        self.points, self.thick = head.points, nn.Conv2d(32, 1, 1)
        self.register_buffer("scale", torch.zeros(()))
        nn.init.zeros_(self.thick.weight), nn.init.zeros_(self.thick.bias)
        self.sure = nn.Conv2d(32, 3, 1)
        nn.init.zeros_(self.sure.weight), nn.init.zeros_(self.sure.bias)
        self.points.output.register_forward_pre_hook(lambda _, x: setattr(self, "last", x[0]))

    def forward(self, x):
        out, _ = self.points(feature_pyramid(x.float(), SIDE, SIDE, 5))
        near = out[:, 2].float() + self.scale
        self.sureness = self.sure(self.last).float().clamp(-4, 4)
        return torch.stack([near, near + F.softplus(self.thick(self.last)[:, 0].float() - 3)], 1)


def batch(rows, flips):
    pick = lambda a: torch.from_numpy(np.stack([a[r, :, ::-1] if f else a[r] for r, f in zip(rows, flips)])).cuda()
    x = torch.from_numpy(np.stack([notes[r, f] for r, f in zip(rows, flips)])).cuda()
    label = pick(told).long()
    z = torch.stack([pick(front), pick(back)], 1)
    z[:, 1][label == 1] = float("nan")
    return x, label, z.log(), lens[torch.as_tensor(rows, device="cuda")]


def normals(logz, f, step):
    z = logz.exp()
    p = torch.stack([z * across / f[:, None, None, None], z * across[:, None] / f[:, None, None, None], z], -1)
    a, b = p[:, :, :-step, step:] - p[:, :, :-step, :-step], p[:, :, step:, :-step] - p[:, :, :-step, :-step]
    return F.normalize(torch.linalg.cross(a, b, dim=-1), dim=-1, eps=1e-9)


def same_surface(label, truth, step):
    a, b, c = label[:, :-step, :-step], label[:, :-step, step:], label[:, step:, :-step]
    flat = lambda q, r: (q - r).abs() < .02 * step
    z, x, y = truth[:, :, :-step, :-step], truth[:, :, :-step, step:], truth[:, :, step:, :-step]
    return ((a == b) & (a == c) & (a > 0))[:, None] & flat(z, x) & flat(z, y)


def per_thing(values, keep, group, n):
    keep, group = keep.flatten(), group.flatten()[keep.flatten()]
    total = torch.zeros(n, device="cuda").index_add_(0, group, values.flatten()[keep])
    return total, torch.zeros(n, device="cuda").index_add_(0, group, torch.ones_like(group, dtype=torch.float))


def loss_of(said, label, truth, f, apart, facing, sure=None):
    n = len(said) * THINGS
    group = (label + THINGS * torch.arange(len(said), device="cuda")[:, None, None])[:, None].expand(-1, 2, -1, -1)
    keep = (label > 0)[:, None] & truth.isfinite()
    off = said - truth.nan_to_num()
    share = torch.tensor([1., BACK], device="cuda")[None, :, None, None].expand_as(off)
    weight = per_thing(share, keep, group, n)[0]
    there = weight > 100
    middle = per_thing(off * share, keep, group, n)[0] / weight.clamp_min(1)
    mine = middle[group] if apart else 0
    each, whole = (off - mine).abs(), middle.abs()
    if sure is not None:
        each = each * sure[:, :2].exp() - SURE_SHAPE * sure[:, :2]
        by_place = per_thing(sure[:, 2:].expand_as(off) * share, keep, group, n)[0] / weight.clamp_min(1)
        whole = whole * by_place.exp() - SURE_PLACE * by_place
    shape = per_thing(each * share, keep, group, n)[0] / weight.clamp_min(1)
    loss = shape[there].mean() + (whole[there].mean() if apart else 0)
    if facing:
        for step in (2, 8):
            ok = same_surface(label, truth, step)
            true = normals(truth.nan_to_num(), f, step)
            wrong = 1 - (normals(said, f, step) * true).sum(-1)
            some, count = per_thing(wrong * share[..., :-step, :-step], ok, group[..., :-step, :-step], n)
            total = per_thing(share[..., :-step, :-step], ok, group[..., :-step, :-step], n)[0]
            loss = loss + NORMALS / 2 * (some / total.clamp_min(1))[count > 100].mean()
    return loss


@torch.inference_mode()
def read(net, save=None, bare=False):
    rows, keep, doubts = [], {}, []
    test = [i for i in info if i[0] >= first_test and i[3] != "taught"]
    for r in range(first_test, len(told)):
        x, label, truth, f = batch([r], [0])
        said = net(x)
        if bare:
            said[:, 1] = said[:, 0]
        faces, true = normals(said, f, 2), normals(truth.nan_to_num(), f, 2)
        angle = torch.rad2deg(torch.acos((faces * true).sum(-1).clamp(-1, 1)))[0]
        ok = same_surface(label, truth, 2)[0]
        floor = (label[0] == 1)
        if floor.sum() > 2000:
            off = (said - truth)[0, 0][floor]
            rows.append((r, 1, "floor", 0, (off - off.median()).abs().mean().item(), 0, angle[0][ok[0] & floor[:-2, :-2]].mean().item(), 0, off.median().abs().item(), 0, 0))
        for i in (i for i in test if i[0] == r):
            mask = label[0] == i[1]
            if mask.sum() < 400:
                continue
            a, t = said[0][:, mask], truth[0][:, mask]
            shift = (a[0] - t[0]).median() if bare else (a - t).median()
            per = i[5] / i[4]
            wrong = (a - shift - t).abs().mean(1) * per
            some = torch.arange(0, a.shape[1], max(1, a.shape[1] // 100), device="cuda")
            unsure = -net.sureness[0][:, mask][:, some]
            doubts.append(torch.cat([unsure, (a - shift - t).abs()[:, some] * per, shift.abs().expand(1, len(some)), torch.full((1, len(some)), len(rows), device="cuda")]).cpu())
            alone = ((a[0] - t[0]) - (a[0] - t[0]).median()).abs().mean().item() * per
            a, t = (a - shift).exp(), t.exp()
            both = (torch.minimum(a[1], t[1]) - torch.maximum(a[0], t[0])).clamp_min(0)
            overlap = (both.sum() / (torch.maximum(a[1], t[1]) - torch.minimum(a[0], t[0])).sum()).item()
            small = mask[:-2, :-2]
            turned = [angle[k][ok[k] & small].mean().item() for k in (0, 1)]
            rows.append((r, i[1], i[2], per, wrong[0].item(), wrong[1].item(), *turned, shift.abs().item(), overlap, alone))
        if save is not None and r in save:
            keep[r] = said[0].cpu().numpy()
    net.doubts = torch.cat(doubts, 1).numpy()
    return rows, keep


@torch.inference_mode()
def lined_up(net):
    off = []
    for r in range(0, first_test, 40):
        x, label, truth, _ = batch([r], [0])
        near = truth[:, 0] - net(x)[:, 0]
        off += [near[label == k].nanmedian() for k in label.unique() if k > 0]
    net.scale += torch.stack(off).median()
    return net


def summary(rows):
    scans = int(sum("b9" in str(n)[:2] for n in meta["names"])) + first_test
    return "".join(f"\n    {name}: " + part([r for r in rows if (r[0] < scans) == first]) for name, first in (("scans", True), ("kubric", False)))


def part(rows):
    things, floor = np.array([r[4:] for r in rows if r[2] != "floor"], float), np.array([r[4:] for r in rows if r[2] == "floor"], float)
    m = np.nanmean(things, 0)
    return f"things {len(things)}: front {m[0]:.4f} (alone {m[6]:.4f}) back {m[1]:.4f} of size, facing front {m[2]:.1f} back {m[3]:.1f} deg, overlap {m[5]:.3f}, place {np.nanmedian(things[:, 4]):.3f} | floor bend {np.nanmean(floor[:, 0]):.4f} facing {np.nanmean(floor[:, 2]):.1f} place {np.nanmedian(floor[:, 4]):.3f}"


def run(arm, seed, steps, every):
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), lined_up(Net().cuda())
    new = [*net.thick.parameters(), *net.sure.parameters()]
    pull = torch.optim.AdamW([dict(params=net.points.parameters(), lr=1e-4), dict(params=new, lr=1e-3)], weight_decay=.01)
    plan = torch.optim.lr_scheduler.LambdaLR(pull, lambda s: min(1, (s + 1) / 100) * .5 * (1 + np.cos(np.pi * s / steps)))
    began = time.time()
    for step in range(1, steps + 1):
        x, label, truth, f = batch(rng.integers(first_test, size=BATCH), rng.integers(2, size=BATCH))
        loss = loss_of(net(x), label, truth, f, *ARMS[arm][:2], net.sureness if ARMS[arm][2] else None)
        assert loss.isfinite()
        pull.zero_grad(), loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        pull.step(), plan.step()
        if step % every == 0 or step == steps:
            rows, keep = read(net, PICKS if step == steps else None)
            print(arm, seed, step, f"{loss.item():.4f}", f"{(time.time() - began) / step:.2f}s/step", f"{torch.cuda.max_memory_allocated() / 1e9:.1f}GB", summary(rows), flush=True)
    np.savez(OUT / f"{arm}_{seed}.npz", rows=np.array(rows, object), doubts=net.doubts, **{f"said_{r}": v for r, v in keep.items()})
    torch.save(net.state_dict(), OUT / f"{arm}_{seed}.pt")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    steps, seeds = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")]
    PICKS = np.random.default_rng(0).choice(np.arange(first_test, len(told)), 24, replace=False)
    rows, keep = read(lined_up(Net().cuda()), PICKS, True)
    print("Pi4 as it comes, front only", summary(rows), flush=True)
    np.savez(OUT / "pi4.npz", rows=np.array(rows, object), **{f"said_{r}": v for r, v in keep.items()})
    if steps == 0:
        for name in sys.argv[3].split(","):
            net = Net().cuda()
            net.load_state_dict(torch.load(OUT / f"{name}.pt"), strict=False)
            rows, keep = read(net, PICKS)
            print(name, summary(rows), flush=True)
            np.savez(OUT / f"{name}.npz", rows=np.array(rows, object), **{f"said_{r}": v for r, v in keep.items()})
        sys.exit()
    for seed in seeds:
        for arm in sys.argv[3].split(","):
            run(arm, seed, steps, max(1, steps // 2))
