# One photo in and all the simple shapes it shows out, floor and walls included, the 64 most seen at most: python -m genpoint3d.model.whole_picture <lessons.pt, or several with commas, each read beside the others> <out folder> <a save to go on from, or new> <steps> <photos a step, from each lessons.pt> <photos taught, of each> <steps read at, or more, and joined to grade the things' shapes by the one surface they make together>
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from genpoint3d.model.shape_slots import BANDS, NOTE, NOTES_SPREAD, waves
from genpoint3d.model.scene import Scene, nearest_way, placed, stands_at, ways_to_write
from genpoint3d.model.simple_shapes import FORMS, INSIDE, SIDE, SPOTS, WIDTH, Asker, best_of, cells, ending, farther, filled_by, flat_rays, form_of, kind_starts, knobs_away, overlap, scene_drawn, shape_of, superfrustum, turn_from_6d, two, ways_of

QUESTIONS, LAYERS, ASKED_AT, RATE, READ_ON, READ_EVERY, READERS = 64, 6, 64, 5e-4, 200, 1000, 4
FAR, SAYS_SO, SURE, PLACED, EXISTS, MARKED, LENS, BEARING = 10., 5., 1., .5, 5., 5., 1., (2., 2., 6.)
SURFACE, TWICE, CUT, ROOM, ON_SKIN, ON_OURS, ITS_PART, BARE = 5., 10., .15, .65, 128, 64, .05, .25
KINDS = ("floor and huge walls", "big", "middle", "small", "hidden from the first photo")


# box: 64 learned questions read the whole photo together, each from its own starting place, and each says a simple shape (a guess from each start, which start, where it stands) or nothing
class Whole(nn.Module):
    def __init__(self, deep_middle, deep_spread, lens_off, starts, beside):
        super().__init__()
        self.note, self.where, self.reference = nn.Linear(NOTE + beside, WIDTH), two(2 * (1 + 2 * BANDS) + 3), two(INSIDE ** 2 * 3 * (1 + 2 * BANDS))
        for name, kept in np.load(NOTES_SPREAD).items():
            self.register_buffer(name, nn.functional.pad(torch.from_numpy(kept).float(), (0, beside), value=float(name == "notes_spread")))
        for name, kept in dict(deep_middle=deep_middle, deep_spread=deep_spread, lens_off=lens_off, starts=starts.clone(), flat=flat_rays().cpu()).items():
            self.register_buffer(name, kept)
        along = (torch.arange(8) + .5) / 8 - .5
        spread_out = torch.cat([torch.cartesian_prod(along, along), torch.tensor([math.log(1 / 8), 0.]).expand(QUESTIONS, 2)], -1)
        self.questions, self.begin = nn.Parameter(torch.randn(QUESTIONS, WIDTH) * .02), nn.Parameter(spread_out)
        self.blocks, self.say = nn.ModuleList(Asker() for _ in range(LAYERS)), ending(len(starts) * 18 + 5)
        self.marks, self.lens = nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH)) for _ in range(2)), ending(1)
        self.register_buffer("by_sight", torch.ones(1))

    # box: The lens the look begins with, Pi4's own; every patch's line of sight and Pi4's points in it
    def patches(self, notes, points, lens, turns=None):
        wide = (self.lens_off / lens)[:, None, None]
        with torch.autocast("cuda", enabled=False):
            aside = self.flat.mean(1) * wide
            sight = aside if turns is None else placed(nn.functional.pad(aside, (0, 1), value=1.) @ turns.transpose(1, 2))[0]
            reference = self.written(points.float())
        told = self.note((notes.float() - self.notes_middle) / self.notes_spread)
        where = self.where(torch.cat([waves(sight), wide.log().expand(-1, sight.shape[1], 1), aside / wide], -1))
        return wide, told + where + self.reference(waves(reference).flatten(-2))

    def written(self, points):
        aside, deep = placed(points)
        return torch.cat([aside, (deep.log() - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)

    def answers(self, x, wide):
        said = self.say(x[:, :QUESTIONS]).float()
        guesses, put = said[..., :-5].unflatten(-1, (len(self.starts), 18)), self.begin + said[..., -5:-1]
        place = torch.cat([put[..., :2] * wide, put[..., 2:3] + wide.log(), self.deep_middle + self.deep_spread * put[..., 3:]], -1)
        return seen_from_the_camera(self.starts + guesses[..., :17], place), guesses[..., 17], place, said[..., -1]

    def thought(self, notes, points, lens):
        with torch.autocast("cuda", torch.bfloat16):
            wide, told = self.patches(notes, points, lens)
            x, of_patches = self.questions.expand(len(lens), -1, -1), self.marks[1](told).transpose(1, 2) / WIDTH ** .5
            marks = [self.marked(x, of_patches)]
            for look in self.blocks:
                x = look(x, told, marks[-1][:, :, 0])
                marks.append(self.marked(x, of_patches))
            wide = self.lens_said(x, wide)
            return x, (*self.answers(x, wide), torch.cat(marks, 2).float(), wide[..., 0].expand(-1, QUESTIONS))

    def forward(self, notes, points, lens):
        return self.thought(notes, points, lens)[1]

    def lens_said(self, x, wide):
        return wide * self.lens(x[:, :QUESTIONS].mean(1, keepdim=True)).float().exp()

    def marked(self, x, of_patches):
        return (self.marks[0](x) @ of_patches)[:, :, None]


def looking_at(place):
    x, y, z = nn.functional.normalize(stands_at(place.detach())[0], dim=-1).unbind(-1)
    z = z.clamp_min(-.999)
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
    def __init__(self, paths, taught):
        pieces = [sorted(Path(path).glob("*.pt")) if Path(path).is_dir() else [path] for path in paths]
        files, ends = [torch.load(piece, weights_only=False, mmap=True) for some in pieces for piece in some], np.cumsum([0] + [len(some) for some in pieces])
        self.notes = [[kept[k] for k in ("notes", "dinov3")] for kept in files]
        self.names, self.taught = [name for kept in files for name in kept["names"]], taught
        few = [seen_most(kept) for kept in files]
        for k in ("knobs", "turns", "at", "middle", "half", "huge", "seen", "spots"):
            setattr(self, k, torch.cat([kept[k][one].cuda() for kept, one in zip(files, few)]))
        frames = lambda k, *each: torch.cat([kept[k].view(-1, *each) for kept in files]).cuda()
        self.true_lens, self.looks, self.lens = frames("true_lens"), frames("looks", SIDE ** 2), frames("lens")
        self.points = torch.cat([kept["points"].view(-1, SIDE ** 2, INSIDE ** 2, 3) for kept in files])
        self.cameras = torch.cat([kept["cameras"].view(-1, 4, 4) if "cameras" in kept else torch.eye(4).expand(kept["lens"].numel(), 4, 4) for kept in files]).float().cuda()
        self.many_frames = torch.cat([torch.full((len(kept["names"]),), kept["lens"][0].numel()) for kept in files]).cuda()
        self.first_frame = self.many_frames.cumsum(0) - self.many_frames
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
        aside, deep = placed(self.middle)
        self.place = torch.cat([aside, (self.half[:, None] / deep).log(), deep.log()], -1)
        assert self.place.isfinite().all()
        seen = (self.looks[self.first_frame[self.picture]] == self.within[:, None]).sum(-1)
        many = self.many_frames[self.picture] > 1
        seen = torch.where(many, seen, self.seen)
        self.kind = torch.where(self.huge, 0, 1 + (seen < 12).long() + (seen < 4).long() + (many & (seen < 1)).long())
        self.loose = (self.kind > 0) & (self.kind < 4)
        self.of_picture = [(self.picture == i).nonzero()[:, 0] for i in range(len(self.names))]
        self.things = things_together([kept["things"] for kept in files], self.first_photo) if all("things" in kept for kept in files) else {}
        if self.things:
            self.thing_shown, self.skin_shown = skin_in_the_photo([kept["things"] for kept in files], self.true_lens[self.first_frame])

    def notes_of(self, ours):
        where, notes = [], []
        for beside, first, end in zip(self.notes, self.first_photo, self.first_photo[1:]):
            mine = ((ours >= first) & (ours < end)).nonzero()[:, 0]
            if len(mine):
                where.append(mine), notes.append([x[ours[mine] - first] for x in beside])
        return torch.cat(where).argsort(), notes

    def photo(self, pictures, read=None):
        order, notes = read or self.notes_of(pictures.cpu())
        told, frames = torch.cat([torch.cat([x.cuda() for x in beside], -1) for beside in notes])[order.cuda()], self.first_frame[pictures]
        assert told.dim() == 3
        return told, self.points[frames.cpu()].cuda(), self.lens[frames]

    # box: What the first photo shows in every patch
    def looks_of(self, pictures):
        return self.looks[self.first_frame[pictures]]

    def patches_of(self, rows):
        return (self.looks_of(self.picture[rows]) == self.within[rows, None]).float()

    def eye(self, rows):
        return -self.middle[rows] / self.half[rows, None]

    def rows_of(self, pictures):
        rows = [self.of_picture[i] for i in pictures.tolist()]
        return torch.cat(rows), torch.arange(len(rows), device="cuda").repeat_interleave(torch.tensor([len(one) for one in rows], device="cuda"))


# box: One to one: every true shape of the photo is given the question whose shape, where it stands, is least wrong about inside and outside at the shape's spots, and whose place is nearest, weighed as in the lesson, and whose marked patches fit best
@torch.no_grad()
def paired(cost, batch):
    by_photo = cost.cpu().split(torch.bincount(batch).tolist())
    return torch.cat([k * QUESTIONS + torch.from_numpy(linear_sum_assignment(one.numpy())[1]) for k, one in enumerate(by_photo)]).cuda()


def matched(data, said, rows, batch):
    raws, sures, place, exists, marks, *_ = said
    knobs, turns, at = [x.unflatten(0, exists.shape)[batch] for x in best_of(raws.flatten(0, 1), sures.flatten(0, 1))]
    cost = FAR * off_at_its_spots([knobs, turns, at], place[batch], data, rows) + bearing(misses(data, place[batch], rows[:, None])) - SAYS_SO * exists.sigmoid()[batch]
    return paired(cost + MARKED * mismarked_by_each(marks[:, :, -1], data, rows, batch), batch)


# box: The patches a question marks as its shape's against the true ones, patch by patch and as a whole; a shape on no patch's middle teaches nothing
def mismarked(marks, true):
    true = true.expand_as(marks)
    by_patch = nn.functional.binary_cross_entropy_with_logits(marks, true, reduction="none").mean(-1)
    whole = 1 - (2 * (marks.sigmoid() * true).sum(-1) + 1) / (marks.sigmoid().sum(-1) + true.sum(-1) + 1)
    return (by_patch + whole) * (true.sum(-1) > 0)


def mismarked_by_each(marks, data, rows, batch):
    return torch.cat([mismarked(marks[of], data.patches_of(some)[:, None]) for some, of in zip(rows.split(64), batch.split(64))])


# box: Place and size graded in the picture: what was said is put in the world through the true lens, and the said lens has its own lesson
def in_the_picture(said, true_lens):
    raws, sures, place, exists, marks, wide = said
    off = (wide * true_lens[:, None]).log()[..., None]
    return (raws, sures, torch.cat([place[..., :2] / off.exp(), place[..., 2:3] - off, place[..., 3:]], -1), exists, marks, wide), LENS * off.abs().log1p().mean()


# box: How far the skin of a said shape, standing where it is said to stand, is from spots written in a true shape's box, in that box's unit
def stands_off(shape, place, data, rows, spots):
    middle, size = stands_at(place)
    wide = (len(rows),) + (1,) * (place.dim() - 1)
    grow, shift = data.half[rows].view(wide) / size, (data.middle[rows].view(*wide[:-1], 3) - middle) / size
    return knobs_away(shape, spots * grow[..., None, :] + shift[..., None, :]) / grow


def off_at_its_spots(shape, place, data, rows):
    spots = data.spots[rows][:, torch.randint(SPOTS, (ASKED_AT,), device="cuda")].float()
    share = farther(spots[..., :3], data.eye(rows))
    return ((stands_off(shape, place, data, rows, spots[:, None, :, :3]) / share[:, None]).clamp(-1, 1) - (spots[..., 3] / share).clamp(-1, 1)[:, None]).abs().mean(-1)


def misses(data, place, rows):
    return places_off(place, data.place[rows])


def places_off(place, want):
    return torch.stack([(place[..., :2] - want[..., :2]).norm(dim=-1) / want[..., 2].exp(), (place[..., 2] - want[..., 2]).abs(), (place[..., 3] - want[..., 3]).abs()], -1)


def bearing(missed):
    return (missed.log1p() * missed.new_tensor(BEARING)).sum(-1)


# box: A question that is no shape's and marks mostly the backdrop, the sky and scenery beyond the floor, gets no yes-or-no lesson and is not counted as extra
def on_the_backdrop(data, marks, pictures, which):
    on, beyond = marks[:, -1] > 0, (data.looks_of(pictures) == -1).repeat_interleave(QUESTIONS, 0)
    return ((on & beyond).sum(-1) * 2 > on.sum(-1)).index_fill(0, which, False)


# box: The lessons: the true kind and that kind's guess against the true shape written exactly, in the way nearest to the guess, the place, and whether a shape is there
def pulls(data, said, rows, which, pictures, graded=1.):
    raws, sures, place, exists, marks, *_ = (x.flatten(0, 1) for x in said)
    kind = data.form[rows]
    raw = raws[which, kind]
    want = torch.cat([nearest_way(data.ways[rows], kind, raw), data.at[rows]], -1)
    shape = shape_of(raw)
    wrong = (raw[..., :8] - want[..., :8]).abs().mean(-1) + (shape[1] - turn_from_6d(want[..., 8:14])).abs().mean((-1, -2)) + (shape[2] - want[..., 14:]).abs().mean(-1)
    there, asked = torch.zeros_like(exists).index_fill_(0, which, 1.), ~on_the_backdrop(data, marks, pictures, which)
    return dict(answer=wrong.mean(), sure=SURE * nn.functional.cross_entropy(sures[which], kind), place=PLACED * bearing(misses(data, place[which], rows)).mean(),
                exists=EXISTS * nn.functional.binary_cross_entropy_with_logits(exists, there, weight=asked.float() * graded), marks=MARKED * mismarked(marks[which], data.patches_of(rows)[:, None]).mean())


# box: How far every spot is from the skin of each thing's own solid, below 0 inside
def off_the_things(things, own, spots):
    within = torch.einsum("tsi,tij->tsj", spots - things["stands"][own, None], things["turns"][own]) / things["sizes"][own, None, None]
    held = within.clamp(-ROOM, ROOM)
    read = nn.functional.grid_sample(things["fields"][things["asset"][own], None].float(), (held / ROOM).flip(-1)[:, None, None], align_corners=True)[:, 0, 0, 0]
    return (read + (within - held).norm(dim=-1)) * things["sizes"][own, None]


# box: The things of every file in one row, each scan kept once
def things_together(files, first_photo):
    scans = {name: (j, k) for j, things in enumerate(files) for k, name in enumerate(things["assets"])}
    row, solids = {name: at for at, name in enumerate(scans)}, ("skins", "fields")
    joined = {k: torch.cat([things[k] for things in files]) for k in ("turns", "stands", "sizes", "taught", "pixels")} | {k: torch.stack([files[j][k][at].half() if k == "fields" else files[j][k][at] for j, at in scans.values()]) for k in solids}
    joined |= dict(picture=torch.cat([things["picture"] + first for things, first in zip(files, first_photo)]), asset=torch.cat([torch.tensor([row[name] for name in things["assets"]])[things["asset"]] for things in files]))
    return {k: v.cuda() for k, v in joined.items()}


# box: The true skin that every patch's middle shows, and whose it is
def skin_in_the_photo(files, lens):
    wide, first = math.isqrt(files[0]["shown"].shape[1]), np.cumsum([0] + [len(things["picture"]) for things in files]).tolist()
    middle = ((torch.arange(SIDE) + .5) * wide / SIDE).long()
    patches, across = (middle[:, None] * wide + middle).flatten(), ((middle + .5) / wide - .5).cuda()
    ways = ways_of(torch.stack(torch.meshgrid(across, across, indexing="xy"), -1).flatten(0, 1) / lens[:, None, None])
    whose = [things["shown"][:, patches].long() for things in files]
    return torch.cat([torch.where(one < 0, one, one + many) for one, many in zip(whose, first)]).cuda(), torch.cat([things["far"][:, patches, None] for things in files]).cuda() * ways


# box: The patches that show the true skin nearest to each shape, and in the last row the patches that show bare skin
@torch.no_grad()
def patches_of_its_skin(data, picture, shapes):
    things = data.things
    whose = data.thing_shown[picture]
    away = superfrustum(torch.einsum("nsi,nij->nsj", data.skin_shown[picture] - shapes[2][:, None], shapes[1]), shapes[0][:, None]) / things["sizes"][whose]
    nearest = torch.cat([away, torch.full((1, len(whose)), CUT, device="cuda")]).argmin(0)
    return nn.functional.one_hot(nearest, len(away) + 1).T * (whose >= 0)


# box: Spots on, around and away from the skin of every thing the photo shows, and in and around every shape said to be there
def asked_around(things, shown, shapes):
    knobs, turns, middles = (x.detach() for x in shapes)
    skin = things["skins"][things["asset"][shown]][:, torch.randint(things["skins"].shape[1], (2 * ON_SKIN,), device="cuda")]
    spots = torch.cat([skin[:, :ON_SKIN], skin[:, ON_SKIN:] + .04 * torch.randn_like(skin[:, ON_SKIN:]), (torch.rand(len(shown), ON_SKIN, 3, device="cuda") - .5) * 2 * ROOM], 1)
    around = (torch.rand(len(knobs), ON_OURS, 3, device="cuda") - .5) * 1.2 * (knobs[:, None, :3] + 2 * knobs[:, None, 4:5])
    return (spots * things["sizes"][shown, None, None]) @ things["turns"][shown].transpose(1, 2) + things["stands"][shown, None], around @ turns.transpose(1, 2) + middles[:, None]


# box: Near the skin a distance counts in full, farther off by its log, so a shape far from its thing is still pulled
def eased(off):
    return off.clamp(-CUT, CUT) + off.sign() * CUT / 2 * (off.abs() / CUT).clamp_min(1).log()


# box: The shapes of a photo, joined, against its things, joined: how wrong the distance to the skin is, how deep a spot is in two shapes at once, which shapes are part of a thing, which stand on a thing we do not teach, where a thing's skin is left bare, and which things' it is
def off_the_surface(things, picture, shapes):
    own = (things["picture"] == picture).nonzero()[:, 0]
    shown = own[things["taught"][own]]
    of_things, of_ours = asked_around(things, shown, shapes)
    spots, sizes = torch.cat([of_things.flatten(0, 1), of_ours.flatten(0, 1)]), things["sizes"][own]
    true = off_the_things(things, own, spots[None])
    size = torch.cat([things["sizes"][shown].repeat_interleave(3 * ON_SKIN), sizes[true[:, len(shown) * 3 * ON_SKIN:].argmin(0)]])
    said = superfrustum(torch.einsum("nsi,nij->nsj", spots - shapes[2][:, None], shapes[1]), shapes[0][:, None]) / size
    said = torch.cat([said, torch.full((2, len(spots)), 9., device="cuda")])
    (ours, second), nearest = (x[:2] for x in said.topk(2, 0, largest=False))
    missed, many = (eased(ours) - eased(true.amin(0) / size)).abs() / CUT, 3 * ON_SKIN * len(shown)
    twice = -second.clamp(-CUT, 0) / CUT
    on_skin = lambda x: x[:many].view(len(shown), -1)[:, :ON_SKIN]
    bare = on_skin(ours.detach()) > CUT
    share = nn.functional.one_hot(torch.where(bare, len(said), on_skin(nearest[0])), len(said) + 1).float().mean(1)[:, :len(shapes[0])]
    left = (bare.float().mean(1) > BARE).nonzero()[:, 0]
    want = torch.stack([torch.cat([(x.amax(0) + x.amin(0)) / 2, .75 * (x.amax(0) - x.amin(0)).amax()[None]]) for x in (of_things[j, :ON_SKIN][bare[j]] for j in left)]) if len(left) else spots.new_zeros(0, 4)
    part, (near, nearest_thing) = (share > ITS_PART).any(0), off_the_things(things, own, shapes[2].detach()[None]).min(0)
    untaught = ~part & ~things["taught"][own][nearest_thing] & (near < sizes[nearest_thing])
    return missed[:many].mean() + missed[many:].view(-1, ON_OURS)[part].sum() / ON_OURS / part.sum().clamp_min(1), twice.mean(), part, untaught, want, shown[left]


# box: The floor keeps the lesson of a true shape; the other shapes are graded only by the one surface they make together, a shape that is part of no thing is told no, one standing on a thing we do not teach is told nothing, a bare piece of skin calls the spare question that is nearest and surest it is there, and each marks the patches that show its skin
def pulls_together(data, said, pictures):
    things = data.things
    rows, batch = data.rows_of(pictures)
    share = data.huge[rows].float().mean()
    rows, batch = rows[data.huge[rows]], batch[data.huge[rows]]
    floor = matched(data, said, rows, batch)
    raws, sures, place, exists, marks, *_ = (x.flatten(0, 1) for x in said)
    scene = scene_of(raws, sures, place, exists)
    there = scene.there.index_fill(0, floor, False)
    missed, twice, yes, let_be, wants = [], [], torch.zeros_like(there).index_fill_(0, floor, True), torch.zeros_like(there), []
    its_skin, bare_skin = torch.zeros_like(marks[:, 0]), []
    for i, picture in enumerate(pictures.tolist()):
        ours = i * QUESTIONS + there[i * QUESTIONS:(i + 1) * QUESTIONS].nonzero()[:, 0]
        shapes = [x[ours] for x in (scene.knobs, scene.turns, scene.middles)]
        off, deep, part, untaught, want, left = off_the_surface(things, picture, shapes)
        patches = patches_of_its_skin(data, picture, shapes) * things["taught"][data.thing_shown[picture]].float()
        its_skin[ours] = patches[:-1]
        bare_skin.append(patches[-1] * (data.thing_shown[picture] == left[:, None]))
        missed.append(off), twice.append(deep), wants.append(want)
        yes[ours[part]], let_be[ours[untaught]] = True, True
    of, wants = torch.arange(len(wants), device="cuda").repeat_interleave(torch.tensor([len(x) for x in wants], device="cuda")), torch.cat(wants)
    aside, deep = placed(wants[:, :3])
    wants = torch.cat([aside, (wants[:, 3:] / deep).log(), deep.log()], -1)
    called = paired(bearing(places_off(said[2][of].detach(), wants[:, None])) - SAYS_SO * said[3][of].detach().sigmoid() + 1e4 * (yes | let_be).view(-1, QUESTIONS)[of], of) if len(of) else of
    yes[called], its_skin[called] = True, torch.cat(bare_skin)
    of_things = yes.index_fill(0, floor, False)
    asked = ~let_be & ~on_the_backdrop(data, marks, pictures, yes.nonzero()[:, 0])
    alone = pulls(data, said, rows, floor, pictures)
    return {k: share * alone[k] for k in ("answer", "sure", "place")} | dict(
        marks=share * alone["marks"] + (1 - share) * MARKED * mismarked(marks[of_things], its_skin[of_things, None]).sum() / of_things.sum().clamp_min(1) / marks.shape[1],
        exists=EXISTS * nn.functional.binary_cross_entropy_with_logits(exists, yes.float(), weight=asked.float()), surface=SURFACE * torch.stack(missed).mean(), twice=TWICE * torch.stack(twice).mean(),
        called=PLACED * bearing(places_off(place[called], wants)).sum() / (things["taught"] & torch.isin(things["picture"], pictures)).sum()), rows, floor


def turned_off(data, raw, rows):
    lean = turn_from_6d(raw[..., 8:14]).transpose(-1, -2) @ turn_from_6d(nearest_way(data.ways[rows], data.form[rows], raw)[..., 8:14])
    return ((lean.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos().rad2deg()


def told_turns(data, raws, rows, which):
    kind = data.form[rows]
    off = turned_off(data, raws[which, kind], rows)
    turned = data.loose[rows] & (kind != FORMS.index("ball"))
    sorts = {"all": turned, "seen on 4 patches or more": turned & (data.kind[rows] < 3)} | {name: turned & (kind == j) for j, name in enumerate(FORMS)}
    return ", ".join(f"{name} {off[m].median():.1f} middle {off[m].mean():.1f} mean, {100 * (off[m] > 20).float().mean():.0f}% past 20 of {m.sum()}" for name, m in sorts.items() if m.any())


def told_together(data, rows, found, built):
    asked = torch.full_like(data.picture, -1).index_put_((rows,), torch.arange(len(rows), device="cuda"))
    pairs, stuck = asked[data.pairs[:, :2]], data.pairs[:, 2]
    pairs, stuck = pairs[(pairs >= 0).all(1)], stuck[(pairs >= 0).all(1)]
    both = lambda m: f"both found {100 * found[pairs[m]].all(1).float().mean():.1f}% of {m.sum()}, one {(found[pairs[m]].sum(1) == 1).sum()}, none {(~found[pairs[m]].any(1)).sum()}"
    how = data.how[rows]
    sorts = dict(single=how == 0, touching=how == 1, stuck=how > 1) | {"in one look": how == 3, "each in its own look": how == 2}
    told = [f"{name} {100 * found[m].float().mean():.1f}% of {m.sum()} overlap {built[m].mean():.3f}" for name, one in sorts.items() if (m := one & data.loose[rows]).any()]
    return ", ".join(told) + "".join(f" | pairs {name}: {both(m)}" for name, m in (("in one look", stuck == 2), ("each in its own look", stuck == 1)) if m.any())


# box: The score: shapes found, extra ones, place, then form, by size, and the share of the photo where the built scene shows the right shape
@torch.no_grad()
def read(say, data, pictures, title, step):
    said = [torch.cat(x) for x in zip(*((*first, marks[:, :, -1:].clone(), wide) for *first, marks, wide in map(say, pictures.split(8))))]
    rows, batch = data.rows_of(pictures)
    which = matched(data, said, rows, batch)
    raws, sures, place, exists, marks, *_ = (x.flatten(0, 1) for x in said)
    best = best_of(raws[which], sures[which])
    true, own = filled_by([data.knobs[rows], data.turns[rows], data.at[rows]]), filled_by(best)
    stands = standing(best, place[which], data, rows)
    form, stood, off = overlap(own, true), overlap(stands, true), misses(data, place[which], rows)
    beyond = on_the_backdrop(data, marks, pictures, which)
    in_picture = in_the_picture(said, data.true_lens[pictures])[0][2].flatten(0, 1)[which]
    near, says = (off[:, 0] < .5) & (off[:, 1] < math.log(1.5)), exists[which] > 0
    found = near & says
    scene, ways = scene_of(raws, sures, place, exists), ways_of(data.flat_middles / data.true_lens[pictures, None, None])
    there = scene.there.nonzero()[:, 0]
    hit, far, *_ = scene_drawn([x[there] for x in (scene.knobs, scene.turns, scene.middles)], ways[there // QUESTIONS])
    first = torch.full((len(exists), far.shape[-1]), torch.inf, device="cuda").index_put_((there,), torch.where(hit, far, torch.inf)).unflatten(0, (-1, QUESTIONS)).min(1)
    right = torch.full((len(pictures), QUESTIONS + 1), -2, device="cuda").index_put_((batch, which % QUESTIONS), data.within[rows])
    right[:, -1] = -1
    shown = (right.gather(1, torch.where(first.values.isfinite(), first.indices, QUESTIONS)) == data.looks_of(pictures)).float().mean(1)
    print(f"READ step {step} {title}: right shape shown on {100 * shown.mean():.1f}% of the photo, extra a photo {(((exists > 0) & ~beyond).sum() - found.sum()).item() / len(pictures):.1f}"
          + "".join(f" | {name} ({m.sum()}): found {100 * found[m].float().mean():.0f}%, sideways {100 * off[m, 0].median():.0f}% size {100 * off[m, 1].median():.0f}% distance {100 * off[m, 2].median():.0f}%, form {form[m].mean():.3f}, where it stands {stood[m].mean():.3f}" for j, name in enumerate(KINDS) if (m := data.kind[rows] == j).any()), flush=True)
    loose, extra = data.loose[rows], ((exists > 0) & ~beyond).index_fill(0, which, False).sum().item() / len(pictures)
    built = lambda m: f"{(stood * says)[m].mean():.3f}"
    print(f"FOUND step {step} {title}: {100 * found[loose].float().mean():.1f}% of the {loose.sum()} off the floor, extra {extra:.2f} a photo, not counting {((exists > 0) & beyond).sum().item() / len(pictures):.2f} on the backdrop", flush=True)
    print(f"TURN step {step} {title}: degrees off the nearest right way, off the floor, {told_turns(data, raws, rows, which)}", flush=True)
    print(f"TOGETHER step {step} {title}: {told_together(data, rows, found, stood * says)}", flush=True)
    print(f"BUILT step {step} {title}: overlap where it stands, 0 when it does not say yes, off the floor {built(loose)} (" + ", ".join(f"{name} {built(data.kind[rows] == j)}" for j, name in enumerate(KINDS) if (data.kind[rows] == j).any()) + f"), through the true lens {(overlap(standing(best, in_picture, data, rows), true) * says)[loose].mean():.3f}, said there but no shape's {extra:.2f} a photo", flush=True)
    print(f"FORMS step {step} {title}: {told_forms(data.form[rows][loose], form_of(best[0])[loose], found[loose])}", flush=True)
    print(f"KIND SAID step {step} {title}: {told_forms(data.form[rows][loose], sures[which].argmax(-1)[loose], found[loose] | True)}", flush=True)
    print(f"APART step {step} {title}: off the floor, said to be there {says[loose].float().mean():.2f}, near enough {near[loose].float().mean():.2f}, sideways of those said to be there {100 * off[loose & says, 0].median():.0f}%", flush=True)
    pictured, lens_off = misses(data, in_picture, rows), (said[5][:, 0] * data.true_lens[pictures]).log().abs()
    print(f"IN THE PICTURE step {step} {title}: off the floor, sideways {100 * pictured[loose, 0].median():.0f}% size {100 * pictured[loose, 1].median():.0f}%, in the world {100 * off[loose, 0].median():.0f}% and {100 * off[loose, 1].median():.0f}%; the lens off by {100 * lens_off.median():.1f}%, 9 in 10 under {100 * lens_off.quantile(.9):.1f}%", flush=True)
    by_marks = paired(mismarked_by_each(said[4][:, :, -1], data, rows, batch), batch)
    print(f"KIND BY MARKS step {step} {title}: {told_forms(data.form[rows][loose], sures[by_marks].argmax(-1)[loose], found[loose] | True)}", flush=True)
    own, mine = data.patches_of(rows) > 0, marks[which, -1] > 0
    weight = mine.float()
    middle = weight @ data.flat_middles / weight.sum(-1, keepdim=True).clamp_min(1) * said[5].flatten(0, 1)[which, None]
    by_middle = torch.where(weight.any(-1, keepdim=True), torch.cat([middle, place[which, 2:]], -1), place[which])
    print(f"YARDSTICK step {step} {title}: off the floor, overlap where it stands, yes or not, {stood[loose].mean():.3f}; with sideways from the middle of its own marks through the lens it says {overlap(standing(best, by_middle, data, rows), true)[loose].mean():.3f}", flush=True)
    print(f"MARKS step {step} {title}: off the floor, the patches marked and true over those marked or true {((mine & own).sum(-1) / (mine | own).sum(-1).clamp_min(1))[loose & own.any(-1)].mean():.2f}", flush=True)
    if data.things:
        up = scene.there.index_fill(0, which[data.huge[rows]], False).unflatten(0, (-1, QUESTIONS))
        its_skin = torch.cat([patches_of_its_skin(data, picture, [x.unflatten(0, up.shape)[i, one] for x in (scene.knobs, scene.turns, scene.middles)])[:-1] for i, (picture, one) in enumerate(zip(pictures.tolist(), up))]) > 0
        marked, seen = marks[up.flatten(), -1] > 0, its_skin.any(-1)
        print(f"MARKS ON ITS OWN SKIN step {step} {title}: off the floor, the patches marked and showing the true skin nearest to the shape over those marked or showing it {((marked & its_skin).sum(-1) / (marked | its_skin).sum(-1).clamp_min(1))[seen].mean():.2f} of the {seen.sum()} shapes said to be there and nearest to skin on a patch's middle", flush=True)
    return dict(raws=raws, sures=sures, place=place, exists=exists, which=which, rows=rows, pictures=pictures, marks=marks[:, -1:].half(), wide=said[5], form=form, stands=stood, off=off, found=found, shown=shown)


def standing(shape, place, data, rows):
    return torch.cat([stands_off([x[one] for x in shape], place[one], data, rows[one], cells()) < 0 for one in torch.arange(len(rows), device="cuda").split(64)])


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


def drawn(first_photos, taught, by_set):
    orders = [torch.empty(0, dtype=torch.long)] * len(taught)
    while True:
        orders = [torch.cat([order, first + torch.randperm(many)]) if len(order) < asked else order for order, first, many, asked in zip(orders, first_photos, taught, by_set)]
        yield torch.cat([order[:asked] for order, asked in zip(orders, by_set)])
        orders = [order[asked:] for order, asked in zip(orders, by_set)]


def read_ahead(data, some):
    with ThreadPoolExecutor(READERS) as readers:
        coming = deque()
        for pictures in some:
            coming.append((pictures, readers.submit(data.notes_of, pictures)))
            if len(coming) > 2 * READERS:
                pictures, read = coming.popleft()
                yield pictures.cuda(), read.result()


def main(lessons, out, begun_from, steps, at_once, taught, *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths, by_set, taught = lessons.split(","), [int(x) for x in at_once.split(",")], [int(x) for x in taught.split(",")]
    assert len(paths) == len(by_set) == len(taught)
    together, steps, reads, at_once, data = "joined" in reads, int(steps), {int(x) for x in reads if x != "joined"}, sum(by_set), Lessons(paths, taught)
    data.flat_middles = flat_rays().mean(1)
    span = lambda first, end: torch.arange(first, end, device="cuda")
    shown = torch.cat([span(first, first + many) for first, many in zip(data.set_photo, taught)])
    learnt = torch.isin(data.picture, shown)
    deep = data.place[learnt, 3]
    written = shape_of(torch.cat([data.ways[:, 0], data.at], -1))
    ceiling = torch.cat([overlap(filled_by([x[one] for x in written]), filled_by([data.knobs[one], data.turns[one], data.at[one]])) for one in span(0, len(data.kind)).split(256)])
    for path, many, first, end in zip(paths, taught, data.set_photo, data.set_photo[1:]):
        print(f"{path}: photos {data.names[first]} to {data.names[end - 1]}, the first {many} of {end - first} taught", flush=True)
    print(f"{len(shown)} photos taught with {learnt.sum()} shapes, {len(data.names) - len(shown)} not | no network, the true shapes as written: " + ", ".join(f"{name} {ceiling[data.kind == j].mean():.3f}" for j, name in enumerate(KINDS)), flush=True)
    torch.manual_seed(0)
    head = Whole(deep.mean(), deep.std(), (data.lens[data.first_frame] / data.true_lens)[shown].median(), kind_starts, sum(x.shape[-1] for x in data.notes[0]) - NOTE).cuda()
    if begun_from != "new":
        head.load_state_dict(torch.load(begun_from, weights_only=False, mmap=True)["head"])
        print(f"started from {begun_from}", flush=True)
    highest = RATE if begun_from == "new" else RATE / 2
    fast = torch.optim.AdamW(head.parameters(), lr=highest, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, highest, steps, pct_start=.05 if begun_from == "new" else .01)
    groups = {}
    for j, (path, many) in enumerate(zip(paths, taught)):
        first, which_set = data.set_photo[j], f" {Path(path).name if Path(path).is_dir() else Path(path).parent.name}" if len(paths) > 1 else ""
        groups["TAUGHT" + which_set] = (j, first + torch.linspace(0, many - 1, min(READ_ON, many)).round().long().cuda())
        groups["UNSEEN" + which_set] = (j, span(first + many, data.set_photo[j + 1]))
    groups = {title: (j, some) for title, (j, some) in groups.items() if len(some)}

    def read_all(step):
        return {title: read(lambda some: head(*data.photo(some)), data, some, title, step) for title, (_, some) in groups.items()}

    def save(step, read_now):
        by_own_set = {title: read_now[title] | dict(names=data.names[data.set_photo[j]:data.set_photo[j + 1]], pictures=some - data.set_photo[j], rows=read_now[title]["rows"] - data.set_row[j]) for title, (j, some) in groups.items()}
        torch.save(dict(head=head.state_dict(), step=step, names=data.names, **by_own_set), out / f"{step}.pt")

    begun, lessons_read = time.time(), read_ahead(data, drawn(data.set_photo, taught, by_set))
    last = {} if begun_from == "new" else read_all(0)
    if last:
        save(0, last)
    for step, (pictures, notes) in zip(range(1, steps + 1), lessons_read):
        fast.zero_grad()
        rows, batch = data.rows_of(pictures)
        said, lens_missed = in_the_picture(head(*data.photo(pictures, notes)), data.true_lens[pictures])
        if together:
            parts, rows, which = pulls_together(data, said, pictures)
        else:
            which = matched(data, said, rows, batch)
            parts = pulls(data, said, rows, which, pictures)
        parts["lens"] = lens_missed
        if step in (1, 100, 250, 1000, steps // 2, steps):
            print(f"PULL step {step}: {shares(head, data, parts, said, rows, which)}", flush=True)
        if step in (1, 10, 100) or step % 250 == 0:
            print(f"PARTS step {step}: " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()), flush=True)
        sum(parts.values()).backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        fast.step(), rate.step()
        if step in (1, 10, 100) or step % 250 == 0:
            print(f"step {step}, {"/".join(f"{step * a / b:.1f}" for a, b in zip(by_set, taught) if b)} asks a shape, {(time.time() - begun) / step:.3f}s a step, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step in reads or step % READ_EVERY == 0 or step == steps:
            read_now = read_all(step)
            for title in last:
                loose = data.loose[last[title]["rows"]]
                print(f"CHANGED step {step} {title}: off the floor, shapes whose question is another than at the last read {(last[title]['which'] != read_now[title]['which'])[loose].float().mean():.2f}", flush=True)
            last = read_now
            save(step, read_now)
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
