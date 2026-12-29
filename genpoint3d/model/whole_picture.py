# One photo in, read by Pi4 on its own, and all its simple shapes out, floor and walls included, the 64 most seen at most: python -m genpoint3d.model.whole_picture <lessons.pt, or several with commas, each read beside the others> <kind, then _dinov3, _own_look, _marks, _every (every block graded, not the last alone), _picture (place and size graded in the picture, the lens an answer of its own) and _sight (the turn said against the line of sight) as wanted> <out folder> <a save to go on from, or new> <steps> <photos a step, from each lessons.pt> <photos taught, of each> <steps read at, or more>
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from genpoint3d.model.shape_slots import BANDS, NOTE, NOTES_SPREAD, waves
from genpoint3d.model.scene import Scene, nearest_way, stands_at, ways_to_write
from genpoint3d.model.simple_shapes import FORMS, INSIDE, SIDE, SPOTS, WIDTH, Asker, Block, best_of, cells, ending, farther, filled_by, flat_rays, form_of, kind_starts, knobs_away, overlap, scene_drawn, shape_of, turn_from_6d, two, ways_of

QUESTIONS, LAYERS, ASKED_AT, RATE, READ_ON, READ_EVERY = 64, 6, 64, 5e-4, 200, 1000
FAR, SAYS_SO, SURE, PLACED, EXISTS, MARKED, LENS, BEARING = 10., 5., 1., .5, 5., 5., 1., (2., 2., 6.)
KINDS = ("floor and huge walls", "big", "middle", "small")


# box: 64 learned questions read the whole photo together, each from its own starting place, and each says a simple shape (a guess from each start, which start, where it stands) or nothing
class Whole(nn.Module):
    def __init__(self, deep_middle, deep_spread, lens_off, starts, beside=0, own_look=False, marks=False, picture=False, sight=False):
        super().__init__()
        self.note, self.where, self.reference = nn.Linear(NOTE + beside, WIDTH), two(2 * (1 + 2 * BANDS) + 3), two(INSIDE ** 2 * 3 * (1 + 2 * BANDS))
        for name, kept in np.load(NOTES_SPREAD).items():
            self.register_buffer(name, nn.functional.pad(torch.from_numpy(kept).float(), (0, beside), value=float(name == "notes_spread")))
        for name, kept in dict(deep_middle=deep_middle, deep_spread=deep_spread, lens_off=lens_off, starts=starts.clone(), flat=flat_rays().cpu()).items():
            self.register_buffer(name, kept)
        along = (torch.arange(8) + .5) / 8 - .5
        spread_out = torch.cat([torch.cartesian_prod(along, along), torch.tensor([math.log(1 / 8), 0.]).expand(QUESTIONS, 2)], -1)
        self.questions, self.begin = nn.Parameter(torch.randn(QUESTIONS, WIDTH) * .02), nn.Parameter(spread_out)
        self.blocks, self.say = nn.ModuleList(Asker() if own_look else Block() for _ in range(LAYERS)), ending(len(starts) * 18 + 5)
        self.own_look, self.marks = own_look, nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH)) for _ in range(2)) if marks else None
        self.lens = ending(1) if picture else None
        self.register_buffer("by_sight", torch.ones(1) if sight else None)
        assert own_look or not marks

    def patches(self, notes, points, lens):
        wide = (self.lens_off / lens)[:, None, None]
        middles = self.flat.mean(1).expand(len(lens), -1, -1)
        told = self.note((notes.float() - self.notes_middle) / self.notes_spread)
        return wide, told + self.where(torch.cat([waves(middles * wide), wide.log().expand(-1, SIDE ** 2, 1), middles], -1)) + self.reference(waves(self.written(points)).flatten(-2))

    def written(self, points):
        deep = points[..., 2:].clamp_min(.05)
        return torch.cat([points[..., :2] / deep, (deep.log() - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)

    def answers(self, x, wide):
        said = self.say(x[:, :QUESTIONS]).float()
        guesses, put = said[..., :-5].unflatten(-1, (len(self.starts), 18)), self.begin + said[..., -5:-1]
        place = torch.cat([put[..., :2] * wide, put[..., 2:3] + wide.log(), self.deep_middle + self.deep_spread * put[..., 3:]], -1)
        raws = self.starts + guesses[..., :17]
        if self.by_sight is not None:
            raws = seen_from_the_camera(raws, place)
        return raws, guesses[..., 17], place, said[..., -1]

    def forward(self, notes, points, lens, every=False):
        with torch.autocast("cuda", torch.bfloat16):
            wide, told = self.patches(notes, points, lens)
            x = self.questions.expand(len(lens), -1, -1)
            marks, said = [x.new_zeros(len(x), QUESTIONS, 0, SIDE ** 2)] * (LAYERS + 1), []
            if self.marks:
                of_patches = self.marks[1](told).transpose(1, 2) / WIDTH ** .5
                marks = [self.marked(x, of_patches)]
            for i, block in enumerate(self.blocks if self.own_look else ()):
                x = block(x, told, marks[i][:, :, 0] if self.marks else None)
                if self.marks:
                    marks.append(self.marked(x, of_patches))
                said.append(x)
            if not self.own_look:
                x = torch.cat([x, told], 1)
                for block in self.blocks:
                    x = block(x)
                    said.append(x)
            told_by = range(LAYERS) if every else [LAYERS - 1]
            x, wide = torch.cat([said[i][:, :QUESTIONS] for i in told_by]), wide.repeat(len(told_by), 1, 1)
            wide = self.lens_said(x, wide)
            return *self.answers(x, wide), torch.cat([torch.cat(marks[i:i + 2] if every else marks, 2) for i in told_by]).float(), wide[..., 0].expand(-1, QUESTIONS)

    def lens_said(self, x, wide):
        return wide * self.lens(x[:, :QUESTIONS].mean(1, keepdim=True)).float().exp() if self.lens else wide

    def marked(self, x, of_patches):
        return (self.marks[0](x) @ of_patches)[:, :, None]


def looking_at(place):
    x, y, z = nn.functional.normalize(nn.functional.pad(place[..., :2].detach(), (0, 1), value=1.), dim=-1).unbind(-1)
    return torch.stack([1 - x * x / (1 + z), -x * y / (1 + z), x, -x * y / (1 + z), 1 - y * y / (1 + z), y, -x, -y, z], -1).unflatten(-1, (3, 3))


# box: The turn is said as if the shape stood straight ahead, and turned with the line of sight to where the network says the shape stands
def seen_from_the_camera(raws, place):
    turns = (looking_at(place)[..., None, None, :, :] * raws[..., 8:14].unflatten(-1, (2, 1, 3))).sum(-1).flatten(-2)
    return torch.cat([raws[..., :8], turns, raws[..., 14:]], -1)


# box: The scene so far: the said shapes that are there, a list of simple shapes in the first camera's frame and Pi4's unit of that photo
def scene_of(raws, sures, place, exists):
    (knobs, turns, at), (middle, size) = best_of(raws, sures), stands_at(place)
    knobs = torch.cat([knobs[:, :3] * size, knobs[:, 3:4], knobs[:, 4:5] * size, knobs[:, 5:]], -1)
    return Scene(knobs, turns, middle + size * at, torch.full_like(middle, .7), exists.sigmoid(), exists > 0)


def seen_most(kept):
    rank = torch.zeros_like(kept["picture"])
    for i in range(len(kept["names"])):
        rows = (kept["picture"] == i).nonzero()[:, 0]
        rank[rows[kept["seen"][rows].argsort(descending=True)]] = torch.arange(len(rows))
    return rank < QUESTIONS


def pairs_among(pairs, few, first):
    pairs = pairs[few[pairs[:, :2]].all(1)]
    return torch.cat([few.cumsum(0)[pairs[:, :2]] - 1 + first, pairs[:, 2:]], 1)


class Lessons:
    def __init__(self, paths, taught, arm):
        pieces = [sorted(Path(path).glob("*.pt")) if Path(path).is_dir() else [path] for path in paths]
        files, ends = [torch.load(piece, weights_only=False, mmap=True) for some in pieces for piece in some], np.cumsum([0] + [len(some) for some in pieces])
        self.notes = [[kept[k] for k in ("notes", "dinov3") if k == "notes" or k in arm] for kept in files]
        self.names, self.taught = [name for kept in files for name in kept["names"]], taught
        few = [seen_most(kept) for kept in files]
        for k in ("knobs", "turns", "at", "middle", "half", "huge", "seen", "spots"):
            setattr(self, k, torch.cat([kept[k][one].cuda() for kept, one in zip(files, few)]))
        self.looks, self.points, self.lens, self.true_lens = (torch.cat([kept[k].cuda() for kept in files]) for k in ("looks", "points", "lens", "true_lens"))
        self.first_photo, self.first_row = (np.cumsum([0] + many).tolist() for many in ([len(kept["names"]) for kept in files], [one.sum().item() for one in few]))
        self.set_photo, self.set_row = [self.first_photo[end] for end in ends], [self.first_row[end] for end in ends]
        self.picture = torch.cat([kept["picture"][one] + first for kept, one, first in zip(files, few, self.first_photo)]).cuda()
        self.within = torch.cat([(torch.arange(len(one)) - torch.searchsorted(kept["picture"], kept["picture"]))[one] for kept, one in zip(files, few)]).cuda()
        self.pairs = torch.cat([torch.empty(0, 3, dtype=torch.long)] + [pairs_among(kept["pairs"], one, first) for kept, one, first in zip(files, few, self.first_row) if "pairs" in kept]).cuda()
        self.pairs = self.pairs[~self.huge[self.pairs[:, :2]].any(1)]
        self.how = torch.zeros_like(self.picture).index_fill_(0, self.pairs[:, :2].flatten(), 1).index_fill_(0, self.pairs[self.pairs[:, 2] > 0, :2].flatten(), 2).index_fill_(0, self.pairs[self.pairs[:, 2] > 1, :2].flatten(), 3)
        self.form = form_of(self.knobs)
        self.ways = ways_to_write(self.knobs, self.turns)
        print(f"{sum((~one).sum().item() for one in few)} of {sum(map(len, few))} shapes left out: past the {QUESTIONS} most seen of their photo", flush=True)
        deep = self.middle[:, 2:]
        self.place = torch.cat([self.middle[:, :2] / deep, (self.half[:, None] / deep).log(), deep.log()], -1)
        assert self.place.isfinite().all()
        self.kind = torch.where(self.huge, 0, 1 + (self.seen < 12).long() + (self.seen < 4).long())
        self.of_picture = [(self.picture == i).nonzero()[:, 0] for i in range(len(self.names))]

    def photo(self, pictures):
        ours, where, notes = pictures.cpu(), [], []
        for beside, first, end in zip(self.notes, self.first_photo, self.first_photo[1:]):
            mine = ((ours >= first) & (ours < end)).nonzero()[:, 0]
            where.append(mine), notes.append(torch.cat([x[ours[mine] - first].cuda() for x in beside], -1))
        return torch.cat(notes)[torch.cat(where).argsort().cuda()], self.points[pictures], self.lens[pictures]

    def patches_of(self, rows):
        return (self.looks[self.picture[rows]] == self.within[rows, None]).float()

    def eye(self, rows):
        return -self.middle[rows] / self.half[rows, None]

    def rows_of(self, pictures):
        rows = [self.of_picture[i] for i in pictures.tolist()]
        return torch.cat(rows), torch.arange(len(rows), device="cuda").repeat_interleave(torch.tensor([len(one) for one in rows], device="cuda"))


# box: One to one: every true shape of the photo is given the question whose shape, where it stands, is least wrong about inside and outside at the shape's spots, and whose place is nearest, weighed as in the lesson, and with marks whose patches fit best
@torch.no_grad()
def paired(cost, batch):
    by_photo = cost.cpu().split(torch.bincount(batch).tolist())
    return torch.cat([k * QUESTIONS + torch.from_numpy(linear_sum_assignment(one.numpy())[1]) for k, one in enumerate(by_photo)]).cuda()


def matched(data, said, rows, batch):
    raws, sures, place, exists, marks, *_ = said
    knobs, turns, at = [x.unflatten(0, exists.shape)[batch] for x in best_of(raws.flatten(0, 1), sures.flatten(0, 1))]
    spots = data.spots[rows][:, torch.randint(SPOTS, (ASKED_AT,), device="cuda")].float()
    share = farther(spots[..., :3], data.eye(rows))
    off = (stands_off([knobs, turns, at], place[batch], data, rows, spots[:, None, :, :3]) / share[:, None]).clamp(-1, 1) - (spots[..., 3] / share).clamp(-1, 1)[:, None]
    cost = FAR * off.abs().mean(-1) + bearing(misses(data, place[batch], rows[:, None])) - SAYS_SO * exists.sigmoid()[batch]
    if marks.shape[2]:
        cost = cost + MARKED * mismarked(marks[batch, :, -1], data.patches_of(rows)[:, None])
    return paired(cost, batch)


# box: The patches a question marks as its shape's against the true ones, patch by patch and as a whole; a shape on no patch's middle teaches nothing
def mismarked(marks, true):
    true = true.expand_as(marks)
    by_patch = nn.functional.binary_cross_entropy_with_logits(marks, true, reduction="none").mean(-1)
    whole = 1 - (2 * (marks.sigmoid() * true).sum(-1) + 1) / (marks.sigmoid().sum(-1) + true.sum(-1) + 1)
    return (by_patch + whole) * (true.sum(-1) > 0)


# box: Place and size graded in the picture: what was said is put in the world through the true lens, and the said lens has its own lesson
def in_the_picture(said, true_lens):
    raws, sures, place, exists, marks, wide = said
    off = (wide * true_lens.repeat(len(wide) // len(true_lens))[:, None]).log()[..., None]
    return (raws, sures, torch.cat([place[..., :2] / off.exp(), place[..., 2:3] - off, place[..., 3:]], -1), exists, marks, wide), LENS * off.abs().log1p().mean()


# box: How far the skin of a said shape, standing where it is said to stand, is from spots written in a true shape's box, in that box's unit
def stands_off(shape, place, data, rows, spots):
    middle, size = stands_at(place)
    wide = (len(rows),) + (1,) * (place.dim() - 1)
    grow, shift = data.half[rows].view(wide) / size, (data.middle[rows].view(*wide[:-1], 3) - middle) / size
    return knobs_away(shape, spots * grow[..., None, :] + shift[..., None, :]) / grow


def misses(data, place, rows):
    want = data.place[rows]
    return torch.stack([(place[..., :2] - want[..., :2]).norm(dim=-1) / want[..., 2].exp(), (place[..., 2] - want[..., 2]).abs(), (place[..., 3] - want[..., 3]).abs()], -1)


def bearing(missed):
    return (missed.log1p() * missed.new_tensor(BEARING)).sum(-1)


# box: The lessons: the true kind and that kind's guess against the true shape written exactly, in the way nearest to the guess, the place, and whether a shape is there
def pulls(data, said, rows, which):
    raws, sures, place, exists, marks, *_ = (x.flatten(0, 1) for x in said)
    kind = data.form[rows]
    raw = raws[which, kind]
    want = torch.cat([nearest_way(data.ways[rows], kind, raw), data.at[rows]], -1)
    shape = shape_of(raw)
    wrong = (raw[..., :8] - want[..., :8]).abs().mean(-1) + (shape[1] - turn_from_6d(want[..., 8:14])).abs().mean((-1, -2)) + (shape[2] - want[..., 14:]).abs().mean(-1)
    there = torch.zeros_like(exists).index_fill_(0, which, 1.)
    return dict(answer=wrong.mean(), sure=SURE * nn.functional.cross_entropy(sures[which], kind), place=PLACED * bearing(misses(data, place[which], rows)).mean(),
                exists=EXISTS * nn.functional.binary_cross_entropy_with_logits(exists, there),
                **(dict(marks=MARKED * mismarked(marks[which], data.patches_of(rows)[:, None]).mean()) if marks.shape[1] else {}))


def told_together(data, rows, found, built):
    asked = torch.full_like(data.picture, -1).index_put_((rows,), torch.arange(len(rows), device="cuda"))
    pairs, stuck = asked[data.pairs[:, :2]], data.pairs[:, 2]
    pairs, stuck = pairs[(pairs >= 0).all(1)], stuck[(pairs >= 0).all(1)]
    both = lambda m: f"both found {100 * found[pairs[m]].all(1).float().mean():.1f}% of {m.sum()}, one {(found[pairs[m]].sum(1) == 1).sum()}, none {(~found[pairs[m]].any(1)).sum()}"
    how = data.how[rows]
    sorts = dict(single=how == 0, touching=how == 1, stuck=how > 1) | {"in one look": how == 3, "each in its own look": how == 2}
    told = [f"{name} {100 * found[m].float().mean():.1f}% of {m.sum()} overlap {built[m].mean():.3f}" for name, one in sorts.items() if (m := one & (data.kind[rows] > 0)).any()]
    return ", ".join(told) + "".join(f" | pairs {name}: {both(m)}" for name, m in (("in one look", stuck == 2), ("each in its own look", stuck == 1)) if m.any())


# box: The score: shapes found, extra ones, place, then form, by size, and the share of the photo where the built scene shows the right shape
@torch.no_grad()
def read(head, data, pictures, title, step):
    said = [torch.cat(x) for x in zip(*(head(*data.photo(some)) for some in pictures.split(8)))]
    rows, batch = data.rows_of(pictures)
    which = matched(data, said, rows, batch)
    raws, sures, place, exists, marks, *_ = (x.flatten(0, 1) for x in said)
    best = best_of(raws[which], sures[which])
    true, own = filled_by([data.knobs[rows], data.turns[rows], data.at[rows]]), filled_by(best)
    stands = standing(best, place[which], data, rows)
    form, stood, off = overlap(own, true), overlap(stands, true), misses(data, place[which], rows)
    near, says = (off[:, 0] < .5) & (off[:, 1] < math.log(1.5)), exists[which] > 0
    found = near & says
    scene, ways = scene_of(raws, sures, place, exists), ways_of(data.flat_middles / data.true_lens[pictures, None, None])
    there = scene.there.nonzero()[:, 0]
    hit, far, *_ = scene_drawn([x[there] for x in (scene.knobs, scene.turns, scene.middles)], ways[there // QUESTIONS])
    first = torch.full((len(exists), far.shape[-1]), torch.inf, device="cuda").index_put_((there,), torch.where(hit, far, torch.inf)).unflatten(0, (-1, QUESTIONS)).min(1)
    right = torch.full((len(pictures), QUESTIONS + 1), -2, device="cuda").index_put_((batch, which % QUESTIONS), data.within[rows])
    right[:, -1] = -1
    shown = (right.gather(1, torch.where(first.values.isfinite(), first.indices, QUESTIONS)) == data.looks[pictures]).float().mean(1)
    print(f"READ step {step} {title}: right shape shown on {100 * shown.mean():.1f}% of the photo, extra a photo {((exists > 0).sum() - found.sum()).item() / len(pictures):.1f}"
          + "".join(f" | {name} ({m.sum()}): found {100 * found[m].float().mean():.0f}%, sideways {100 * off[m, 0].median():.0f}% size {100 * off[m, 1].median():.0f}% distance {100 * off[m, 2].median():.0f}%, form {form[m].mean():.3f}, where it stands {stood[m].mean():.3f}" for j, name in enumerate(KINDS) if (m := data.kind[rows] == j).any()), flush=True)
    loose, extra = data.kind[rows] > 0, (exists > 0).index_fill(0, which, False).sum().item() / len(pictures)
    built = lambda m: f"{(stood * says)[m].mean():.3f}"
    print(f"FOUND step {step} {title}: {100 * found[loose].float().mean():.1f}% of the {loose.sum()} off the floor, extra {extra:.2f} a photo", flush=True)
    print(f"TOGETHER step {step} {title}: {told_together(data, rows, found, stood * says)}", flush=True)
    print(f"BUILT step {step} {title}: overlap where it stands, 0 when it does not say yes, off the floor {built(loose)} (" + ", ".join(f"{name} {built(data.kind[rows] == j)}" for j, name in enumerate(KINDS) if (data.kind[rows] == j).any()) + f"), said there but no shape's {extra:.2f} a photo", flush=True)
    print(f"FORMS step {step} {title}: {told_forms(data.form[rows][loose], form_of(best[0])[loose], found[loose])}", flush=True)
    print(f"KIND SAID step {step} {title}: {told_forms(data.form[rows][loose], sures[which].argmax(-1)[loose], found[loose] | True)}", flush=True)
    print(f"APART step {step} {title}: off the floor, said to be there {says[loose].float().mean():.2f}, near enough {near[loose].float().mean():.2f}, sideways of those said to be there {100 * off[loose & says, 0].median():.0f}%", flush=True)
    true_lens = data.true_lens[pictures]
    pictured, lens_off = misses(data, in_the_picture(said, true_lens)[0][2].flatten(0, 1)[which], rows), (said[5][:, 0] * true_lens).log().abs()
    print(f"IN THE PICTURE step {step} {title}: off the floor, sideways {100 * pictured[loose, 0].median():.0f}% size {100 * pictured[loose, 1].median():.0f}%, in the world {100 * off[loose, 0].median():.0f}% and {100 * off[loose, 1].median():.0f}%; the lens off by {100 * lens_off.median():.0f}%, 9 in 10 under {100 * lens_off.quantile(.9):.0f}%", flush=True)
    if marks.shape[1]:
        by_marks = paired(mismarked(marks.unflatten(0, (-1, QUESTIONS))[batch, :, -1], data.patches_of(rows)[:, None]), batch)
        print(f"KIND BY MARKS step {step} {title}: {told_forms(data.form[rows][loose], sures[by_marks].argmax(-1)[loose], found[loose] | True)}", flush=True)
        own, mine = data.patches_of(rows) > 0, marks[which, -1] > 0
        weight = (marks[which, -1] > 0).float()
        middle = weight @ data.flat_middles / weight.sum(-1, keepdim=True).clamp_min(1) * said[5].flatten(0, 1)[which, None]
        by_middle = torch.where(weight.any(-1, keepdim=True), torch.cat([middle, place[which, 2:]], -1), place[which])
        print(f"YARDSTICK step {step} {title}: off the floor, overlap where it stands, yes or not, {stood[loose].mean():.3f}; with sideways from the middle of its own marks through the lens it says {overlap(standing(best, by_middle, data, rows), true)[loose].mean():.3f}", flush=True)
        print(f"MARKS step {step} {title}: off the floor, the patches marked and true over those marked or true {((mine & own).sum(-1) / (mine | own).sum(-1).clamp_min(1))[loose & own.any(-1)].mean():.2f}", flush=True)
    return dict(raws=raws, sures=sures, place=place, exists=exists, which=which, rows=rows, pictures=pictures, marks=marks[:, -1:].half(), wide=said[5], form=form, stands=stood, off=off, found=found, shown=shown)


def standing(shape, place, data, rows):
    return torch.cat([stands_off([x[one] for x in shape], place[one], data, rows[one], cells()) < 0 for one in torch.arange(len(rows), device="cuda").split(64)])


@torch.no_grad()
def block_by_block(head, data, pictures):
    said = [torch.cat(x, 1) for x in zip(*([x.unflatten(0, (LAYERS, -1)) for x in head(*data.photo(some), True)] for some in pictures.split(8)))]
    rows, batch = data.rows_of(pictures)
    true, loose, told = filled_by([data.knobs[rows], data.turns[rows], data.at[rows]]), data.kind[rows] > 0, []
    for by_block in zip(*said):
        which = matched(data, by_block, rows, batch)
        raws, sures, place, exists = (x.flatten(0, 1) for x in by_block[:4])
        stood = overlap(standing(best_of(raws[which], sures[which]), place[which], data, rows), true)
        told.append(f"{(stood * (exists[which] > 0))[loose].mean():.3f} (extra {(exists > 0).index_fill(0, which, False).sum().item() / len(pictures):.2f}, asked {stood[loose].mean():.3f})")
    return " | ".join(told)


def told_forms(true, said, found):
    table = torch.zeros(len(FORMS), len(FORMS) + 1, dtype=torch.long, device="cuda").index_put_((true, torch.where(found, said, len(FORMS))), torch.ones_like(found, dtype=torch.long), accumulate=True)
    by_name = table.sum(-1) > 0
    of_all, of_found = [(table.diagonal() / asked.clamp_min(1))[by_name].mean() for asked in (table.sum(-1), table[:, :-1].sum(-1))]
    return f"right, each kind weighed the same, on {of_all:.2f} of all, {of_found:.2f} of the found | said " + "/".join(FORMS) + "/not found: " + ", ".join(f"{name} {'/'.join(map(str, row))}" for name, row in zip(FORMS, table.tolist()))


def shares(head, data, parts, said, rows, which):
    norm = lambda pulled: torch.stack([x.norm() for x in pulled]).norm()
    by_lesson = {k: norm(torch.autograd.grad(v, list(head.blocks[-1].parameters()), retain_graph=True)).item() for k, v in parts.items()}
    pulled = torch.cat([x.flatten(2) for x in torch.autograd.grad(sum(parts.values()), list(said[:3]), retain_graph=True)], -1).flatten(0, 1).norm(dim=-1)[which]
    by_kind = [pulled[data.kind[rows] == j].sum().item() for j in range(len(KINDS))]
    told = lambda names, amounts: ", ".join(f"{k} {100 * v / sum(amounts):.0f}%" for k, v in zip(names, amounts))
    return f"by lesson {told(by_lesson, by_lesson.values())} | by kind {told(KINDS, by_kind)}"


def main(lessons, arm, out, begun_from, steps, at_once, taught, *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths, by_set, taught = lessons.split(","), [int(x) for x in at_once.split(",")], [int(x) for x in taught.split(",")]
    assert len(paths) == len(by_set) == len(taught)
    steps, reads, at_once, data = int(steps), {int(x) for x in reads}, sum(by_set), Lessons(paths, taught, arm)
    data.flat_middles = flat_rays().mean(1)
    span = lambda first, end: torch.arange(first, end, device="cuda")
    shown = torch.cat([span(first, first + many) for first, many in zip(data.set_photo, taught)])
    learnt = torch.isin(data.picture, shown)
    deep = data.place[learnt, 3]
    written = shape_of(torch.cat([data.ways[:, 0], data.at], -1))
    ceiling = torch.cat([overlap(filled_by([x[one] for x in written]), filled_by([data.knobs[one], data.turns[one], data.at[one]])) for one in span(0, len(data.kind)).split(256)])
    print(f"{len(shown)} photos taught with {learnt.sum()} shapes, {len(data.names) - len(shown)} not | no network, the true shapes as written: " + ", ".join(f"{name} {ceiling[data.kind == j].mean():.3f}" for j, name in enumerate(KINDS)), flush=True)
    torch.manual_seed(0)
    head = Whole(deep.mean(), deep.std(), (data.lens / data.true_lens)[shown].median(), kind_starts, sum(x.shape[-1] for x in data.notes[0]) - NOTE, own_look="own_look" in arm, marks="marks" in arm, picture="picture" in arm, sight="sight" in arm).cuda()
    if begun_from != "new":
        new, unknown = head.load_state_dict(torch.load(begun_from, weights_only=False, mmap=True)["head"], strict=False)
        assert not unknown and all(name.startswith("lens.") or name == "by_sight" for name in new), (new, unknown)
        print(f"started from {begun_from}, new: {new}", flush=True)
    highest = RATE if begun_from == "new" else RATE / 2
    fast = torch.optim.AdamW(head.parameters(), lr=highest, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, highest, steps, pct_start=.05 if begun_from == "new" else .01)
    groups = {}
    for j, (path, many) in enumerate(zip(paths, taught)):
        first, which_set = data.set_photo[j], f" {Path(path).parent.name}" if len(paths) > 1 else ""
        groups["TAUGHT" + which_set] = (j, first + torch.linspace(0, many - 1, min(READ_ON, many)).round().long().cuda())
        groups["UNSEEN" + which_set] = (j, span(first + many, data.set_photo[j + 1]))
    groups = {title: (j, some) for title, (j, some) in groups.items() if len(some)}
    orders, begun = [torch.empty(0, dtype=torch.long, device="cuda")] * len(paths), time.time()
    last = {} if begun_from == "new" else {title: read(head, data, some, title, 0) for title, (_, some) in groups.items()}
    for step in range(1, steps + 1):
        for j, many in enumerate(taught):
            while len(orders[j]) < by_set[j]:
                orders[j] = torch.cat([orders[j], data.set_photo[j] + torch.randperm(many, device="cuda")])
        pictures = torch.cat([order[:many] for order, many in zip(orders, by_set)])
        orders = [order[many:] for order, many in zip(orders, by_set)]
        said, (rows, batch) = head(*data.photo(pictures), "every" in arm), data.rows_of(pictures)
        said, lens_missed = in_the_picture(said, data.true_lens[pictures]) if head.lens else (said, None)
        times = len(said[0]) // at_once
        rows, batch = rows.repeat(times), torch.cat([batch + at_once * i for i in range(times)])
        which = matched(data, said, rows, batch)
        parts = pulls(data, said, rows, which) | (dict(lens=lens_missed) if head.lens else {})
        loss = sum(parts.values())
        if step in (1, 100, 1000, steps // 2, steps):
            print(f"PULL step {step} {shares(head, data, parts, said, rows, which)}", flush=True)
        fast.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        fast.step(), rate.step()
        if step in (1, 10, 100) or step % 250 == 0:
            print(f"step {step}, {"/".join(f"{step * a / b:.1f}" for a, b in zip(by_set, taught))} asks a shape, " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()) + f", {(time.time() - begun) / step:.3f}s a step, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step in reads or step % READ_EVERY == 0 or step == steps:
            read_now = {title: read(head, data, some, title, step) for title, (_, some) in groups.items()}
            if "every" in arm:
                for title, (_, some) in groups.items():
                    print(f"BLOCKS step {step} {title}: overlap where it stands, 0 when it does not say yes, off the floor, after each block {block_by_block(head, data, some)}", flush=True)
            for title in last:
                loose = data.kind[last[title]["rows"]] > 0
                print(f"CHANGED step {step} {title}: off the floor, shapes whose question is another than at the last read {(last[title]['which'] != read_now[title]['which'])[loose].float().mean():.2f}", flush=True)
            last = read_now
            by_own_set = {title: read_now[title] | dict(pictures=some - data.set_photo[j], rows=read_now[title]["rows"] - data.set_row[j]) for title, (j, some) in groups.items()}
            torch.save(dict(head=head.state_dict(), step=step, names=data.names, **by_own_set), out / f"{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
