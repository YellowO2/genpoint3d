# python -m genpoint3d.model.pushing <lessons, commas> <block_outs.pt> <out.pt> <pushes> [first photos only]: the answers for things that were never built from simple shapes: with no network, every first look is pushed until the surface it makes fits the true one, once, and kept for mending to teach
import sys, time, torch
from genpoint3d.model import player as p
from genpoint3d.model import whole_picture as w
from genpoint3d.model.scene import Build
from genpoint3d.model.simple_shapes import shape_of
paths, looks, out, pushes, few = sys.argv[1].split(","), sys.argv[2], sys.argv[3], int(sys.argv[4]), int((*sys.argv, 0)[5])
print("card free GB", torch.cuda.mem_get_info()[0] / 2**30, flush=True)
data, looks = p.Lessons(paths, None), torch.load(looks, weights_only=False)
assert looks["names"] == data.names
every, kept, since = torch.arange(len(data.names), device="cuda")[:few or None], [], time.time()
for some in every.split(20):
    first = Build(*(looks[k][some.cpu()].cuda() for k in ("raw", "place", "there", "kind")))
    own, lens = looks["own"][some.cpu()].cuda(), data.true_lens[data.first_frame[some]]
    seen = lambda build: p.in_the_world(build, own, lens)
    rows, batch = data.rows_of(some)
    rows, batch = rows[data.huge[rows]], batch[data.huge[rows]]
    begun = seen(first)
    off = w.off_at_its_spots([x[batch] for x in shape_of(torch.nn.functional.pad(begun.raw, (0, 3)))], begun.place[batch], data, rows)
    floor = torch.where(first.there[batch], off, torch.inf).argmin(1)
    raw, place = (x.clone().requires_grad_() for x in (first.raw, first.place))
    pull = torch.optim.Adam([raw, place], .02)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(pull, pushes)
    for _ in range(pushes):
        pull.zero_grad()
        p.lesson(data, seen(Build(raw, place, first.there, first.kind)), some).backward()
        assert raw.grad.isfinite().all() and place.grad.isfinite().all()
        pull.step(), rate.step()
    score = [p.close(data, x, some) for x in (begun, seen(Build(raw.detach(), place.detach(), first.there, first.kind)))]
    kept.append(dict(pictures=some, raw=raw.detach(), place=place.detach(), floor=torch.zeros_like(first.there).index_put_((batch, floor), torch.tensor(True, device="cuda")),
                     **{name: torch.stack([x[x[:, 0] == i, 1:].mean(0) for i in some.tolist()]) for name, x in zip(("before", "after"), score)}))
    done = len(kept) * 20
    print(f"{done} photos, {(time.time() - since) / done:.2f}s a photo: 10%, 5%, room {[[round(x, 3) for x in kept[-1][k].nanmean(0).tolist()] for k in ('before', 'after')]}", flush=True)
kept = {k: torch.cat([x[k] for x in kept]).cpu() for k in kept[0]}
torch.save(dict(names=[data.names[i] for i in kept["pictures"].tolist()], **kept), out)
print("ALL: 10%, 5%, room", [kept[k].nanmean(0).tolist() for k in ("before", "after")], "photos within 5% on .7 of the skin", (kept["after"][:, 1] > .7).sum().item(), "of", len(every))
