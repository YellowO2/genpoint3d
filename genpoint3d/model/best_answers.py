# python -m genpoint3d.model.best_answers <taught lessons, commas> <unseen lessons, commas> <block_outs.pt> <answers.pt of pushing> <out.pt>: for every thing the best answer is kept, the first look itself or the pushed one, by the volume its own shapes share with it; a thing whose best shares less than POOR is told nothing. On the processor, no network
import sys, torch
from genpoint3d.model.scene import Build
from genpoint3d.model.shape_slots import superfrustum
from genpoint3d.model.whole_picture import off_the_things
taught, unseen, looks, pushed, out = sys.argv[1].split(","), sys.argv[2].split(","), *sys.argv[3:6]
POOR, FEWEST = .4, 20
load = lambda path: torch.load(path, weights_only=False, map_location="cpu", mmap=True)
looks, pushed = load(looks), load(pushed)
rows = {picture: i for i, picture in enumerate(pushed["pictures"].tolist())}
kept, table, lesson, base = [], [], [], 0
for path in taught + unseen:
    file = load(path)
    things = file["things"] | {k: file["things"][k].float() for k in ("fields", "skins")}
    lesson.append(torch.zeros(len(things["picture"]), dtype=torch.bool))
    for photo in range(len(file["names"])):
        picture = base + photo
        own = (things["picture"] == photo).nonzero()[:, 0]
        if picture not in rows or not len(own):
            continue
        there, floor = looks["there"][picture], pushed["floor"][rows[picture]]
        raws, places = (torch.stack([looks[k][picture], pushed[k][rows[picture]]]) for k in ("raw", "place"))
        off = (looks["own"][picture].flatten()[0] * file["true_lens"][photo]).log()
        knobs, turns, middles = Build(raws, torch.cat([places[..., :2] / off.exp(), places[..., 2:3] - off, places[..., 3:]], -1), there.expand(len(raws), -1), looks["kind"][picture].expand(len(raws), -1)).shapes()
        apart = off_the_things(things, own, middles.flatten(0, 1).expand(len(own), -1, -1)) / things["sizes"][own, None]
        whose = own[apart.unflatten(1, middles.shape[:2]).sum(1).argmin(0)]
        raw, place, told = raws[-1].clone(), places[-1].clone(), floor & there
        for j in own.tolist():
            if not (things["taught"][j] or path in unseen and things["pixels"][j] >= FEWEST):
                continue
            ours = there & ~floor & (whose == j)
            skin = things["skins"][things["asset"][j]]
            low, high = skin.amin(0) - .25, skin.amax(0) + .25
            spots = (low + torch.rand(20000, 3, generator=torch.Generator().manual_seed(0)) * (high - low)) @ things["turns"][j].T * things["sizes"][j] + things["stands"][j]
            true = off_the_things(things, torch.tensor([j]), spots[None])[0] < 0
            inside = [(superfrustum(torch.einsum("nsi,nij->nsj", spots - m[ours, None], t[ours]), k[ours, None]) < 0).any(0) for k, t, m in zip(knobs, turns, middles)]
            shared = torch.stack([(x & true).sum() / (x | true).sum() for x in inside])
            best = shared.argmax()
            raw[ours], place[ours] = raws[best, ours], places[best, ours]
            lesson[-1][j] = ours.any() and shared[best] >= POOR
            told |= ours & (shared[best] >= POOR)
            sides = (high - low - .5).sort().values
            table.append((picture, path in unseen, ours.sum().item(), (sides[0] / sides[1]).item(), *shared.tolist()))
        kept.append(dict(pictures=torch.tensor(picture), raw=raw, place=place, floor=floor, told=told))
    base += len(file["names"])
assert base == len(looks["names"])
table = torch.tensor(table)
torch.save(dict(names=looks["names"], things=table, lesson=torch.cat(lesson)) | {k: torch.stack([x[k] for x in kept]) for k in kept[0]}, out)
for title, ours in (("taught", table[:, 1] == 0), ("unseen", table[:, 1] == 1), ("taught, flat", (table[:, 1] == 0) & (table[:, 3] < .4))):
    built = table[ours & (table[:, 2] > 0)]
    if len(built):
        best = built[:, 4:].amax(1)
        print(f"{title}: {ours.sum()} things, {len(built)} with a shape on them; shared volume of the first look and the pushed one {[round(x, 3) for x in built[:, 4:].mean(0).tolist()]}, the best {best.mean():.3f}, best is which {built[:, 4:].argmax(1).bincount(minlength=built.shape[1] - 4).tolist()}, left out as poor {(best < POOR).sum()}, the best of those kept {best[best >= POOR].mean():.3f}", flush=True)
