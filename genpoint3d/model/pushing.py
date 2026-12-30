# python -m genpoint3d.model.pushing <taught lessons, commas> <unseen lessons, commas> <block_outs.pt> <out.pt> <pushes>: the answers for things that were never built from simple shapes: with no network, every first look, its flat shapes made square or round as the true thing is, is pushed until the surface it makes fits the true one, once, and kept for mending to teach; a hundred unseen photos are enough for a ceiling, and the first 20 photos say whether to go on
import math, sys, time, torch
from pathlib import Path
from scipy.spatial import ConvexHull
from genpoint3d.model import player as p
from genpoint3d.model import whole_picture as w
from genpoint3d.model.scene import Build
from genpoint3d.model.simple_shapes import shape_of
taught, unseen, looks, out, pushes = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3], Path(sys.argv[4]), int(sys.argv[5])
UNSEEN, FITS, SHARED, LONGEST, FLAT, SQUARE = 100, .75, .59, 1200, .4, .87
print("card free GB", torch.cuda.mem_get_info()[0] / 2**30, flush=True)
data, looks = p.Lessons(taught + unseen, None), torch.load(looks, weights_only=False)
assert looks["names"] == data.names
last = data.set_photo[len(taught)]
data.things["taught"] |= (data.things["picture"] >= last) & (data.things["pixels"] >= 20)
some_thing = torch.isin(torch.arange(len(data.names)), data.things["picture"][data.things["taught"]].cpu())
every, unseen_ones = torch.randperm(last, generator=torch.Generator().manual_seed(0)), last + some_thing[last:].nonzero()[:, 0]
every = torch.cat([every[some_thing[every]], unseen_ones[torch.linspace(0, len(unseen_ones) - 1, UNSEEN).long()]])
kept = [torch.load(out, weights_only=False)] if out.exists() else []
rest = every[~torch.isin(every, kept[0]["pictures"])] if kept else every
print("photos to push", len(rest), "of", len(every), flush=True)

def saved():
    joined = {k: torch.cat([x[k].cpu() for x in kept]) for k in ("pictures", "raw", "place", "floor", "before", "after", "thin_before", "thin_after")}
    torch.save(dict(names=data.names, **joined), out)
    return joined

def thin(build, floor):
    knobs = build.shapes()[0]
    sides = (knobs[..., :3] + 2 * knobs[..., 4:5]).sort(-1).values
    return torch.where(build.there & ~floor, sides[..., 0] / sides[..., 2], torch.nan)

# box: How much of the smallest frame around a flat thing it fills: a board all of it, a plate three quarters; not a number for a thing that is not flat
def fills_its_frame(skin):
    sides = skin.amax(0) - skin.amin(0)
    if sides.min() > FLAT * sides.median():
        return math.nan
    flat = skin[:, torch.arange(3) != sides.argmin()]
    hull = ConvexHull(flat)
    turns = torch.linspace(0, math.pi / 2, 46)
    along = torch.tensor(flat.numpy()[hull.vertices]) @ torch.stack([turns.cos(), turns.sin()])
    across = torch.tensor(flat.numpy()[hull.vertices]) @ torch.stack([-turns.sin(), turns.cos()])
    return hull.volume / ((along.amax(0) - along.amin(0)) * (across.amax(0) - across.amin(0))).min().item()

fills = torch.tensor([fills_its_frame(skin) for skin in data.things["skins"].float().cpu()], device="cuda")

def squared(first, stood, floor, some):
    raw, things, (knobs, _, middles) = first.raw.clone(), data.things, stood.shapes()
    batch, thing = ((things["picture"] == some[:, None]) & things["taught"] & fills[things["asset"]].isfinite()).nonzero(as_tuple=True)
    far = (middles[batch] - things["stands"][thing, None]).norm(dim=-1) / things["sizes"][thing, None]
    far, slot = torch.where((first.there & ~floor)[batch], far, torch.inf).min(1)
    batch, thing, slot = (x[far < .5] for x in (batch, thing, slot))
    square = fills[things["asset"][thing]] > SQUARE
    raw[batch, slot, 3] = torch.where(square, -.9, .9)
    return raw, (batch[square], slot[square])

since = time.time()
for lot, some in enumerate(rest.cuda().split(20)):
    first = Build(*(looks[k][some.cpu()].cuda() for k in ("raw", "place", "there", "kind")))
    own, lens = looks["own"][some.cpu()].cuda(), data.true_lens[data.first_frame[some]]
    seen = lambda build: p.in_the_world(build, own, lens)
    rows, batch = data.rows_of(some)
    rows, batch = rows[data.huge[rows]], batch[data.huge[rows]]
    begun = seen(first)
    off = w.off_at_its_spots([x[batch] for x in shape_of(torch.nn.functional.pad(begun.raw, (0, 3)))], begun.place[batch], data, rows)
    floor = torch.zeros_like(first.there).index_put_((batch, torch.where(first.there[batch], off, torch.inf).argmin(1)), torch.tensor(True, device="cuda"))
    set_right, boards = squared(first, begun, floor, some)
    raw, place = (x.clone().requires_grad_() for x in (set_right, first.place))
    pull = torch.optim.Adam([raw, place], .02)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(pull, pushes)
    for _ in range(pushes):
        pull.zero_grad()
        p.lesson(data, seen(Build(raw, place, first.there, first.kind)), some).backward()
        assert raw.grad.isfinite().all() and place.grad.isfinite().all()
        pull.step(), rate.step()
    ended = seen(Build(raw.detach(), place.detach(), first.there, first.kind))
    before, after = (torch.stack([x[x[:, 0] == i, 1:].mean(0) for i in some.tolist()]) for x in (p.close(data, build, some) for build in (begun, ended)))
    kept.append(dict(pictures=some, raw=raw.detach(), place=place.detach(), floor=floor, before=before, after=after, thin_before=thin(begun, floor), thin_after=thin(ended, floor)))
    square = (raw[..., 3][boards] < 0).float().mean().item()
    each = (time.time() - since) / ((lot + 1) * 20)
    print(f"{(lot + 1) * 20} photos, {each:.2f}s a photo: 10%, 5%, room {[[round(v, 3) for v in x.nanmean(0).tolist()] for x in (before, after)]}, thinnest to longest side {[round(kept[-1][k].nanmedian().item(), 3) for k in ('thin_before', 'thin_after')]}, boards square {square:.2f} of {len(boards[0])}, begun square {(first.raw[..., 3][boards] < 0).float().mean():.2f}", flush=True)
    if len(kept) == 1 and (square < .7 or after[:, 1].nanmean() < FITS or after[:, 2].nanmean() <= SHARED or each * len(rest) > LONGEST):
        saved()
        sys.exit("STOPPED: boards not square, does not fit well enough, shares no more volume than when begun as the first look had it, or would take too long")
    if lot % 10 == 9:
        saved()
joined = saved()
for title, ours in (("taught", joined["pictures"] < last), ("unseen", joined["pictures"] >= last)):
    before, after = joined["before"][ours], joined["after"][ours]
    print(f"{title}: 10%, 5%, room {[[round(v, 3) for v in x.nanmean(0).tolist()] for x in (before, after)]}, thinnest to longest side, tenth lowest and median {[[round(v, 3) for v in joined[k][ours].flatten().nanquantile(torch.tensor([.1, .5])).tolist()] for k in ('thin_before', 'thin_after')]}, shared volume fell on {(after[:, 2] < before[:, 2]).sum()} of {len(after)}", flush=True)
