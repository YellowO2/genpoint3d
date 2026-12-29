# The player: one network that builds a photo's simple shapes with an engine's tools: it looks at its own drawing beside the photo with the same eyes, and adds, swaps, moves, resizes, turns, presses and drops shapes turn after turn until it says done; taught the right next moves from any state of play: python -m genpoint3d.model.player <lessons.pt> <the photo network's save> <out folder> <steps> <games a step> <photos taught> <turns a game> <seed> <what games start from: empty, nudged, or both>
import math
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
from transformers import DINOv3ViTModel

from genpoint3d.inputs.dinov3_notes import WEIGHTS, dinov3_notes
from genpoint3d.model.scene import DRAWN_SIDE, MOVES, PICTURE_SIDE, SPOTS_TO_STAND, Build, drawn, form_off, form_stood, moved, nearest_way, painted, picture_rays, standing_spots, swapped, ways_to_write, written
from genpoint3d.model.shape_slots import BANDS, squashed, superfrustum, turn_from_6d, waves
from genpoint3d.model.simple_shapes import FORMS, SIDE, WIDTH, Block, cells, ending, kind_starts, two
from genpoint3d.model.whole_picture import LAYERS, LENS, QUESTIONS, RATE, SAYS_SO, Lessons, Whole, bearing, mismarked, paired, told_forms

STANDS, READ_AT, FINE, WAVES, FARTHEST_MOVE = len(SPOTS_TO_STAND), (0, 2), 2 * SIDE, 1 + 2 * BANDS, 2.
RATE_FOR = 16
IN_PLAY, BLIND, NOTES_BLIND, OFF, FACING, NO_GAIN, HELD, MARKED = 4, 1 / 8, 1 / 4, .1, .8, .02, 2., 2.
ONCE_MORE, MISSING, LEFT_ALONE, STEADY, NUDGES = .11, .17, 1 / 3, .1, (.048, .048, .1, .035) + (.11,) * 3 + (.08,) * 3 + (.015,) * 3 + (0., 0.)
DINOV3, LOOKED_AT, READ_ON, READS, READ_TOGETHER, GLANCE, BY_HEART = "dinov3at18_", 18, 200, 8, 16, 100, .9
READ_RAYS = torch.arange(DRAWN_SIDE ** 2).view(SIDE, DRAWN_SIDE // SIDE, SIDE, -1)[:, READ_AT][..., READ_AT].permute(0, 2, 1, 3).flatten()
PULLS = dict(add=.25, mend=.25, kind=4., keep=2.5, new=5., done=1., wrong=1., marks=1., go=1., lens=LENS)


class Clock:
    def __init__(self):
        self.on, self.spent = False, Counter()

    @contextmanager
    def __call__(self, name):
        if self.on:
            torch.cuda.synchronize()
        begun = time.perf_counter()
        yield
        if self.on:
            torch.cuda.synchronize()
            self.spent[name] += time.perf_counter() - begun


clock = Clock()
bce = nn.functional.binary_cross_entropy_with_logits


def quiet(layers, *ends):
    for end in ends or [layers]:
        nn.init.zeros_(end.weight), nn.init.zeros_(end.bias)
    return layers


def quiet_two(wide, says=WIDTH):
    layers = two(wide, says)
    return quiet(layers, layers[-1])


def quiet_ending(wide):
    end = ending(wide)
    return quiet(end, end[-1])


# box: The moves for a shape, said from what its question knows and from how the shape stands now
class Fix(nn.Module):
    def __init__(self, told=1):
        super().__init__()
        self.calm, self.say = nn.LayerNorm(WIDTH), quiet_two((1 + told) * WIDTH, sum(MOVES.values()))

    def forward(self, x, *told):
        return self.say(torch.cat([self.calm(x), *told], -1))


def quiet_block():
    block = Block()
    return quiet(block, block.join, block.think[-1])


# box: The same eyes for the photo and for its own drawing: DINOv3, frozen, its notes at layer 18
class Eyes:
    def __init__(self):
        self.model = DINOv3ViTModel.from_pretrained(WEIGHTS, local_files_only=True).cuda().eval()
        self.model.model.layer = self.model.model.layer[:LOOKED_AT]

    def __call__(self, pictures):
        grow = PICTURE_SIDE // DRAWN_SIDE
        with torch.autocast("cuda", torch.bfloat16):
            return dinov3_notes(self.model, pictures.repeat_interleave(grow, 1).repeat_interleave(grow, 2), {DINOV3: LOOKED_AT})[DINOV3].flatten(1, 2).float().clone()


# box: What lies before the player: the drawing of its build from where it stands, as shapes and as a picture, and Pi4's rough points as a faint sketch from the same place
@dataclass
class View:
    stand: torch.Tensor
    eye: torch.Tensor
    ways: torch.Tensor
    first: torch.Tensor
    far: torch.Tensor
    faces: torch.Tensor
    sketch: torch.Tensor
    notes: torch.Tensor

    def blanked(self, blind):
        put = lambda x, nothing: torch.where(blind.view(-1, *(1,) * (x.dim() - 1)), nothing, x)
        return View(self.stand, self.eye, self.ways, put(self.first, -1), put(self.far, torch.inf), put(self.faces, 0.), self.sketch, put(self.notes, 0.))


# box: Reads the view patch by patch: is a shape met, where, facing which way, how far it is from the sketch, and what the eyes say of the drawing
class Look(nn.Module):
    def __init__(self, beside):
        super().__init__()
        self.at, self.stand, self.note = two(len(READ_AT) ** 2 * (6 * WAVES + 6) + 2 * WAVES), nn.Parameter(torch.randn(STANDS, WIDTH) * .02), nn.Linear(beside, WIDTH)

    def forward(self, player, view, middles):
        spots = [player.written(view.eye[:, None] + torch.where(far.isfinite(), far, 0)[..., None] * view.ways) * far.isfinite()[..., None] for far in (view.far, view.sketch)]
        met, sketched = view.far.isfinite(), view.sketch.isfinite()
        apart = torch.where(met & sketched, (view.far / view.sketch).nan_to_num(1.).log().clamp(-2, 2), 0)
        rays = torch.cat([*map(waves, spots), torch.stack([met, sketched, apart], -1), view.faces], -1).unflatten(1, (SIDE ** 2, -1)).flatten(-2)
        return self.at(torch.cat([rays, waves(middles)], -1)) + self.stand[view.stand][:, None] + self.note(view.notes)


# box: The player: it begins as the photo network, with all it knows of seeing shapes and all its questions; what is new says nothing at first, so its first turn is the photo network's block-out: every question also reads the shape it put there as it stands now, and every patch of the photo is told what the drawing shows there; in every layer the entries meet, every question marks its patches, then looks at them, mostly there, then at each other, and the player itself looks at all; it says what looks wrong in every patch of the view, the kind and the moves for every shape, which to drop or add, where to stand next, and done
class Player(Whole):
    def __init__(self, begun_from, beside):
        head = torch.load(begun_from, weights_only=False, mmap=True, map_location="cpu")["head"]
        super().__init__(*torch.tensor([0., 1., 1.]), kind_starts, beside, own_look=True, marks=True, picture=any(name.startswith("lens.") for name in head), sight="by_sight" in head)
        self.load_state_dict(head)
        assert STANDS == 1
        self.now, self.hear, self.look, self.pair, self.whose, self.me = nn.Sequential(two(17 + 4 * WAVES), nn.LayerNorm(WIDTH)), quiet(nn.Linear(WIDTH, WIDTH)), Look(beside), quiet_two(2 * WIDTH), nn.Linear(WIDTH, WIDTH), nn.Parameter(torch.randn(1, WIDTH) * .02)
        self.meet, self.fix, self.go, self.looks_wrong = nn.ModuleList(quiet_block() for _ in range(LAYERS)), Fix(), quiet_ending(STANDS + 1), quiet_ending(1)
        heard = torch.ones(QUESTIONS + 1, QUESTIONS + 1, dtype=torch.bool)
        heard[:-1, -1] = False
        self.register_buffer("heard", heard)

    def turn(self, notes, points, lens, own, build, view):
        with torch.autocast("cuda", torch.bfloat16):
            wide, told = self.patches(notes, points, lens)
            middles = self.flat.mean(1).expand(len(lens), -1, -1)
            put = torch.cat([build.place[..., :2] / own, build.place[..., 2:3] - own.log(), (build.place[..., 3:] - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)
            now = self.now(torch.cat([build.raw[..., :8], turn_from_6d(build.raw[..., 8:14]).flatten(-2), waves(put)], -1))
            cards = self.questions + self.hear(now) * build.there[..., None]
            seen = nn.functional.pad(cards, (0, 0, 0, 1))[torch.arange(len(lens), device=lens.device)[:, None], view.first]
            before = self.look(self, view, middles) + self.whose(seen.unflatten(1, (SIDE ** 2, -1)).mean(2))
            stands, x = build.there.any(1)[:, None, None], torch.cat([cards, self.me.expand(len(lens), -1, -1)], 1)
            both = told + self.pair(torch.cat([told, before], -1)) * stands
            marks = [self.marks_on(x, both)]
            for meet, look in zip(self.meet, self.blocks):
                both = torch.where(stands, meet(both), both)
                x = look(x, both, nn.functional.pad(marks[-1][:, :, 0], (0, 0, 0, 1), value=100.), self.heard)
                marks.append(self.marks_on(x, both))
            go = self.go(x[:, -1]).float()
            return self.answers(x, own), FARTHEST_MOVE * squashed(self.fix(x[:, :QUESTIONS], now).float() / FARTHEST_MOVE), go[:, :-1], go[:, -1], self.looks_wrong(both)[..., 0].float(), torch.cat(marks, 2).float(), self.lens_said(x, wide)

    def marks_on(self, x, both):
        return self.marked(x[:, :QUESTIONS], self.marks[1](both).transpose(1, 2) / WIDTH ** .5)

    # box: The lens the player says itself, in its one go at the photo: the whole game is drawn, built and looked at through it
    @torch.no_grad()
    def own_lens(self, *photo):
        return self(*photo)[5][:, :1, None]


# box: Pi4's rough points seen from where the player stands: the nearest point in every fine square of the view
def sketched(points, lens, wide, looks, eyes):
    at = torch.cat([points[..., :2] * (lens[:, None, None] * wide)[..., None], points[..., 2:]], -1).flatten(1, 2)
    own = torch.einsum("bsni,sij->bsnj", at[:, None] - eyes[:, :, None], looks)
    square = ((own[..., :2] / own[..., 2:].clamp_min(.05) / wide[..., None] + .5) * FINE).floor().long()
    column, row = square.unbind(-1)
    ray = ((row // 2) * SIDE + column // 2) * len(READ_AT) ** 2 + (row % 2) * 2 + column % 2
    inside = (own[..., 2] > .05) & (square >= 0).all(-1) & (square < FINE).all(-1)
    nothing = torch.full((*own.shape[:2], FINE ** 2 + 1), torch.inf, device=own.device)
    return nothing.scatter_reduce(2, torch.where(inside, ray, FINE ** 2), own.norm(dim=-1), "amin")[..., :-1]


# box: Every spot around one photo: the eye there, its lines of sight, and what Pi4's points look like from it
@dataclass
class Around:
    looks: torch.Tensor
    eyes: torch.Tensor
    ways: torch.Tensor
    sketch: torch.Tensor

    @classmethod
    def of(cls, points, lens, wide):
        looks, eyes, ways = standing_spots(points[..., 2].flatten(1).median(1).values, picture_rays().cuda() * wide)
        return cls(looks, eyes, ways, sketched(points, lens, wide, looks, eyes))

    # box: The build drawn once from every spot: what each patch reads of it, and the picture for the eyes
    def drawing(self, build):
        first, far, faces = drawn(build, self.eyes, self.ways)
        return first[..., READ_RAYS], far[..., READ_RAYS], faces[..., READ_RAYS, :], painted(first, faces, build.there)

    def view(self, see, stand, drawing, shown, noted):
        b = torch.arange(len(stand), device=stand.device)
        first, far, faces, picture = (x[b, stand] for x in drawing)
        with clock("eyes"):
            notes = torch.zeros(len(stand), SIDE ** 2, see.model.config.hidden_size, device=stand.device)
            if noted.any():
                notes[noted] = see(picture[noted])
        return View(stand, self.eyes[b, stand], self.ways[b, stand][:, READ_RAYS], first, far, faces, self.sketch[b, stand], notes).blanked(~shown)


def nothing_yet(many):
    raw = torch.zeros(many, QUESTIONS, 14, device="cuda")
    raw[..., 8], raw[..., 12] = 1, 1
    return Build(raw, torch.zeros(many, QUESTIONS, 4, device="cuda"), torch.zeros(many, QUESTIONS, dtype=torch.bool, device="cuda"), torch.zeros(many, QUESTIONS, dtype=torch.long, device="cuda"))


# box: Add: a shape of one kind from the menu, put where it is said to stand
def added(said, kind):
    raws, _, place, _ = said
    return written(raws.gather(2, kind[..., None, None].expand(-1, -1, 1, 17))[:, :, 0], place)


# box: What the tools make of the build when every shape is of these kinds: those that stand are swapped to it and moved, the rest are added
def tools_used(build, said, amounts, kind):
    held = moved(Build(swapped(build.raw, build.kind, kind), build.place, build.there, kind), amounts)
    return [torch.where(build.there[..., None], old, new) for old, new in zip(held, added(said, kind))]


# box: One turn's end: shapes not believed in are dropped, and new ones that are stand; done leaves the build as it stands
def after_turn(build, said, amounts, done):
    kind = said[1].argmax(-1)
    raw, place = tools_used(build, said, amounts, kind)
    ends = done[:, None]
    return Build(torch.where(ends[..., None], build.raw, raw), torch.where(ends[..., None], build.place, place), torch.where(ends, build.there, said[3] > 0), torch.where(ends, build.kind, kind))


# box: The whole game on photos: look, use the tools and go, turn after turn, until done, with the build kept after every turn
@torch.no_grad()
def played(player, see, shown, noted, turns, build, own, *photo):
    around, stand = Around.of(*photo[1:], own), torch.zeros(len(photo[2]), dtype=torch.long, device="cuda")
    ended, kept = stand < 0, []
    for _ in range(turns):
        said, amounts, go, done, *_ = player.turn(*photo, own, build, around.view(see, stand, around.drawing(build), *(build.there.any(-1) & to for to in (shown, noted))))
        ended = ended | (done > 0) & build.there.any(-1)
        build, stand = after_turn(build, said, amounts, ended), go.argmax(-1)
        kept.append((build, ended))
    return kept


# box: What truly looks wrong: a line of sight meets something in only one of the build and the truth, or not as far off, or facing another way
def wrong(far, faces, true_far, true_faces):
    near = (far / true_far).nan_to_num(1.).log().abs() < OFF
    return ((far.isfinite() != true_far.isfinite()) | far.isfinite() & (~near | ((faces * true_faces).sum(-1) < FACING))).float()


# box: The true shapes as the player would write them, each as large as its longest side, where they stand in the world, and where the photo shows them through the player's own lens
class Truth:
    def __init__(self, data, own):
        middle, whole = data.middle + data.half[:, None] * data.at, (data.knobs[:, :3] + 2 * data.knobs[:, 4:5]).amax(-1)
        size, deep, self.form, knobs = whole * data.half, middle[:, 2], data.form, data.knobs.clone()
        knobs[:, [0, 1, 2, 4]] /= whole[:, None]
        self.raw = ways_to_write(knobs, data.turns)
        self.world = torch.stack([middle[:, 0] / deep, middle[:, 1] / deep, (size / deep).log(), deep.log()], -1)
        off = (own[:, 0, 0] * data.true_lens)[data.picture, None]
        self.place = torch.cat([self.world[:, :2] * off, self.world[:, 2:3] + off.log(), self.world[:, 3:]], -1)

    def nearest(self, raw, rows):
        return nearest_way(self.raw[rows], self.form[rows], raw)

    def off(self, raw, place, want, rows):
        stands = self.place[rows]
        apart = place - stands
        return form_off(raw, want) + bearing(torch.stack([apart[..., :2].norm(dim=-1) / stands[..., 2].exp(), apart[..., 2].abs(), apart[..., 3].abs()], -1))

    def build(self, rows):
        return Build(self.raw[rows, 0], self.place[rows], torch.ones_like(rows, dtype=torch.bool), self.form[rows])


# box: Photos the player is in the middle of: how each is built so far, where it stands, turns left, and the build drawn from every spot
@dataclass
class Games:
    pictures: torch.Tensor
    raw: torch.Tensor
    place: torch.Tensor
    there: torch.Tensor
    kind: torch.Tensor
    stand: torch.Tensor
    left: torch.Tensor
    first: torch.Tensor
    far: torch.Tensor
    faces: torch.Tensor
    picture: torch.Tensor

    def __getitem__(self, some):
        return Games(*(getattr(self, f.name)[some] for f in fields(self)))

    def __setitem__(self, some, new):
        for f in fields(self):
            getattr(self, f.name)[some] = getattr(new, f.name)

    def build(self):
        return Build(self.raw, self.place, self.there, self.kind)


class Teacher:
    def __init__(self, data, player, see, turns, pool, starts):
        assert min(map(len, data.of_picture)) > 0
        self.data, self.player, self.see, self.turns, self.starts = data, player, see, turns, starts
        self.own = torch.cat([player.own_lens(*data.photo(some)) for some in torch.arange(len(data.names), device="cuda").split(16)])
        self.truth = Truth(data, self.own)
        self.whose = torch.cat([self.first_seen(some) for some in torch.arange(len(data.names), device="cuda").split(16)])
        self.true_far, self.true_faces = map(torch.cat, zip(*(self.truth_of(some) for some in torch.arange(data.taught[0], device="cuda").split(16))))
        self.games = Games(*(torch.cat(x) for x in zip(*(vars(self.dealt(some)).values() for some in torch.randint(data.taught[0], (pool,), device="cuda").split(16)))))

    def around(self, pictures):
        return Around.of(self.data.points[pictures], self.data.lens[pictures], self.own[pictures])

    # box: Which question first saw each true shape: the one the photo network, before any lesson as a player, answers it with
    @torch.no_grad()
    def first_seen(self, pictures):
        photo, (rows, batch), build = self.data.photo(pictures), self.data.rows_of(pictures), nothing_yet(len(pictures))
        around, own = self.around(pictures), self.own[pictures]
        view = around.view(self.see, build.kind[:, 0], around.drawing(build), build.there[:, 0], build.there[:, 0])
        said, *_, marks, _ = self.player.turn(*photo, own, build, view)
        raw, place = added([x[batch] for x in said], self.truth.form[rows][:, None].expand(-1, QUESTIONS))
        return self.paired(said[3].sigmoid(), build.there, raw, place, rows, batch, marks) % QUESTIONS

    # box: Every shape stands in the question that first saw it, as in play, and one built twice in a free question too
    def scene(self, shapes, rows, batch, many):
        again = torch.cat([rows[:1] < 0, rows[1:] == rows[:-1]])
        slots, twice, free = self.whose[rows], batch[again], torch.rand(many, QUESTIONS, device="cuda")
        free[batch, slots] = 2.
        slots[again] = free.argsort(-1)[twice, torch.arange(len(twice), device="cuda") - torch.searchsorted(twice, twice)]
        build = nothing_yet(many)
        for held, one in zip(vars(build).values(), vars(shapes).values()):
            held[batch, slots] = one
        return build

    def true_scene(self, pictures):
        rows, batch = self.data.rows_of(pictures)
        return self.scene(self.truth.build(rows), rows, batch, len(pictures))

    # box: The truth, drawn once from every spot around its photo
    def truth_of(self, pictures):
        around = self.around(pictures)
        return [x.half() for x in around.drawing(self.true_scene(pictures))[1:3]]

    def looks_wrong(self, games):
        return wrong(games.far, games.faces, self.true_far[games.pictures].float(), self.true_faces[games.pictures].float())

    # box: A true scene with the mistakes the photo network makes on unseen photos, from none to twice as large: shapes missing or built twice, a third left as they are, and the others a little off their place, their size, their turn and their sides, the floor a tenth as much
    def nudged(self, pictures):
        rows, batch = self.data.rows_of(pictures)
        luck = torch.where(self.data.huge[rows], .5, torch.rand(len(rows), device="cuda"))
        times = 1 + (luck > 1 - ONCE_MORE).long() - (luck < MISSING).long()
        rows, batch = rows.repeat_interleave(times), batch.repeat_interleave(times)
        far = 2 * torch.rand(len(pictures), 1, device="cuda")[batch] * (torch.rand(len(rows), 1, device="cuda") > LEFT_ALONE) * torch.where(self.data.huge[rows, None], STEADY, 1.)
        true = self.truth.build(rows)
        return self.scene(Build(*moved(true, torch.randn(len(rows), len(NUDGES), device="cuda") * torch.tensor(NUDGES, device="cuda") * far), true.there, true.kind), rows, batch, len(pictures))

    def begun(self, pictures):
        empty, nudged = nothing_yet(len(pictures)), self.nudged(pictures)
        use = torch.tensor([start == "nudged" for start in self.starts], device="cuda")[torch.randint(len(self.starts), (len(pictures),), device="cuda")]
        return Build(*(torch.where(use.view(-1, *(1,) * (one.dim() - 1)), one, other) for one, other in zip(vars(nudged).values(), vars(empty).values())))

    @torch.no_grad()
    def dealt(self, pictures):
        build, around, left = self.begun(pictures), self.around(pictures), torch.randint(1, self.turns + 1, (len(pictures),), device="cuda")
        return Games(pictures, *vars(build).values(), left * 0, left, *around.drawing(build))

    # box: One to one: every shape that stands is given a true shape, the nearest, with marks whose patches fit best, and those still missing go to the free questions the same way
    @torch.no_grad()
    def paired(self, sure, there, raw, place, rows, batch, marks=None):
        every = rows[:, None].expand(-1, QUESTIONS)
        off = self.truth.off(raw, place, self.truth.nearest(raw, every), every)
        cost = off - SAYS_SO * sure[batch] - HELD * there[batch]
        return paired(cost if marks is None else cost + MARKED * mismarked(marks[batch, :, -1], self.data.patches_of(rows)[:, None]), batch)

    # box: The lesson, one turn of games in play: the true kind, every shape said anew from the photo, the right moves with the tools from what stands, which shapes to keep, which patches of the photo are each one's, where to go, done, and what looks wrong; a game that ends makes room for a new one, drawn in the same go
    def turn(self, some):
        games, data, player, b = self.games[some], self.data, self.player, torch.arange(len(some), device="cuda")
        with clock("data"):
            photo, (rows, batch) = data.photo(games.pictures), data.rows_of(games.pictures)
        build, before, old = games.build(), self.looks_wrong(games), games.there
        with clock("sketch"):
            around = self.around(games.pictures)
        view = around.view(self.see, games.stand, (games.first, games.far, games.faces, games.picture), *(games.there.any(-1) & (some >= share * len(self.games.pictures)) for share in (BLIND, NOTES_BLIND)))
        with clock("network"):
            said, amounts, go, done, looks_wrong, marks, lens = player.turn(*photo, self.own[games.pictures], build, view)
        with clock("pairing"):
            kind = self.truth.form[rows][:, None].expand(-1, QUESTIONS)
            raw, place = tools_used(build[batch], [x[batch] for x in said], amounts[batch], kind)
            which = self.paired(said[3].sigmoid(), old, raw, place, rows, batch, marks)
        with clock("lessons"):
            r, q = torch.arange(len(rows), device="cuda"), which % QUESTIONS
            held, raw, place, stood = old[batch, q], raw[r, q], place[r, q], build.raw[batch, q]
            want = self.truth.nearest(torch.where(held[:, None], swapped(stood, build.kind[batch, q], kind[:, 0]), raw), rows)
            missed, was = self.truth.off(raw, place, want, rows), self.truth.off(stood, build.place[batch, q], want, rows)
            right = torch.zeros_like(old).view(-1).index_fill_(0, which, True).view_as(old)
            gains = torch.zeros(len(some), device="cuda").index_add_(0, batch, (~held | (missed < (1 - NO_GAIN) * was)).float())
            finished = (gains == 0) & ~(old & ~right).any(-1)
            new_raw, new_place = [x[r, q] for x in added([x[batch] for x in said], kind)]
            anew = self.truth.off(new_raw, new_place, self.truth.nearest(new_raw, rows), rows)
            parts = dict(add=anew.mean()) | (dict(mend=held.float().mean() * missed[held].mean()) if held.any() else {})
            each = bce(said[3], right.float(), reduction="none")
            parts |= {name: each[these].mean() for name, these in (("keep", old), ("new", ~old)) if these.any()}
            went, needed = [torch.cat([apart[:, :2] / self.truth.place[rows][:, 2:3].exp(), apart[:, 2:]], -1)[held] for apart in (place - build.place[batch, q], self.truth.place[rows] - build.place[batch, q])]
            self.told = f"miss a shape said anew {anew.mean():.2f}" + (f", {held.sum()} of {old.sum()} moved {missed[held].mean():.2f}, {was[held].mean():.2f} before the move, moves {went.norm(dim=-1).median():.3f} long, {needed.norm(dim=-1).median():.3f} needed, {100 * nn.functional.cosine_similarity(went, needed).median():.0f}% the right way" if held.any() else "") + f", standing {old.sum(-1).float().mean():.1f} a game, at most {old.sum(-1).max()}"
            parts |= dict(kind=nn.functional.cross_entropy(said[1].flatten(0, 1)[which], kind[:, 0]), done=bce(done, finished.float()),
                          wrong=bce(looks_wrong, before[b, games.stand].unflatten(-1, (SIDE ** 2, -1)).mean(-1)), marks=mismarked(marks.flatten(0, 1)[which], data.patches_of(rows)[:, None]).mean())
            if player.lens:
                parts["lens"] = (lens[:, 0, 0] * data.true_lens[games.pictures]).log().abs().log1p().mean()
        with clock("new games"), torch.no_grad():
            ends = (done > 0) & old.any(-1)
            over, after, fresh = ends | (games.left <= 1), after_turn(build, said, amounts, ends), torch.randint(data.taught[0], (len(some),), device="cuda")
            new, anywhere = self.begun(fresh), torch.randint(STANDS, games.stand.shape, device="cuda")
            new_around = self.around(torch.where(over, fresh, games.pictures))
            after = Build(*(torch.where(over.view(-1, *(1,) * (one.dim() - 1)), one, other) for one, other in zip(vars(new).values(), vars(after).values())))
        with clock("drawing"):
            stand = torch.where(torch.rand_like(done) < .5, go.detach().argmax(-1), anywhere)
            games = Games(torch.where(over, fresh, games.pictures), *vars(after).values(), torch.where(over, 0, stand), torch.where(over, self.turns, games.left - 1), *new_around.drawing(after))
            self.games[some] = games
        if not over.all():
            parts["go"] = bce(go[~over], self.looks_wrong(games).mean(-1)[~over])
        return parts


# box: The score, plain code against the true shapes: how much of the built shape and the true one is shared where they stand, and with the middles put together
def shared(build, true):
    (knobs, turns, middles), (true_knobs, true_turns, true_middles) = build.shapes(), true.shapes()
    outer = lambda k: (k[:, :3] + 2 * k[:, 4:5]) / 2
    own = lambda k: cells() * outer(k)[:, None]
    inside = superfrustum(own(true_knobs), true_knobs[:, None]) < 0
    full = [(superfrustum(own(k), k[:, None]) < 0).float().mean(-1) * outer(k).prod(-1) for k in (true_knobs, knobs)]
    world = torch.einsum("npi,nji->npj", own(true_knobs), true_turns)
    both = [(inside & (superfrustum(torch.einsum("npj,nji->npi", world + shift[:, None], turns), knobs[:, None]) < 0)).float().mean(-1) * outer(true_knobs).prod(-1) for shift in (true_middles - middles, 0 * middles)]
    return [one / (sum(full) - one) for one in both]


@torch.no_grad()
def scored(teacher, build, pictures, ended, title, step):
    data, rows, batch = teacher.data, *teacher.data.rows_of(pictures)
    which = teacher.paired(build.there.float(), build.there, build.raw[batch], build.place[batch], rows, batch)
    mine, pictured = Build(*(x.flatten(0, 1)[which] for x in vars(build).values())), teacher.truth.build(rows)
    true = Build(teacher.truth.raw[rows, 0], teacher.truth.world[rows], pictured.there, pictured.kind)
    there, off = mine.there, (mine.place - true.place).abs()
    (stands, form), (own, _), loose = *([torch.where(there, x, 0.) for x in shared(mine, one)] for one in (true, pictured)), data.kind[rows] > 0
    lean = turn_from_6d(mine.raw[:, 8:14]).transpose(-1, -2) @ turn_from_6d(teacher.truth.nearest(mine.raw, rows)[:, 8:14])
    turned = ((lean.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos().rad2deg()
    names, told = form_stood(mine.raw), lambda x: f"{100 * x[there].median():.0f}%"
    print(f"SCORE step {step} {title}: off the floor, overlap where it stands through its own lens {own[loose].mean():.3f}, in the world {stands[loose].mean():.3f}, there with middles put together {form[loose].mean():.3f}; the floor {own[~loose].mean():.3f}, {stands[~loose].mean():.3f} | built {100 * there.float().mean():.0f}%, extra a photo {(build.there.sum() - there.sum()) / len(pictures):.2f}, done {100 * ended.float().mean():.0f}%"
          + (f" | sideways {told(off[:, :2].norm(dim=-1) / true.place[:, 2].exp())} size {told(off[:, 2])} distance {told(off[:, 3])}" if there.any() else "") + f" | kind {told_forms(data.form[rows], names, there)} | overlap by kind through its own lens " + " ".join(f"{name} {own[of].mean():.2f}" for j, name in enumerate(FORMS) if (of := data.form[rows] == j).any())
          + " | turned wrong by, in degrees, median " + " ".join(f"{name} {turned[of].median():.0f}" for j, name in enumerate(FORMS) if name != "ball" and (of := (data.form[rows] == j) & there).any()), flush=True)
    raws = torch.nn.functional.pad(build.raw, (0, 3))[:, :, None]
    return {k: v.flatten(0, 1).cpu() for k, v in dict(raws=raws, sures=raws[..., 0], place=build.place, exists=2. * build.there - 1).items()} | dict(which=which.cpu(), rows=rows.cpu(), pictures=pictures.cpu(), stands=stands.cpu(), own=own.cpu(), ended=ended.cpu())


def together(builds):
    return Build(*(torch.cat(x) for x in zip(*(vars(build).values() for build in builds))))


# box: The whole game from an empty scene, scored after every turn, with its drawing shown, with what the eyes say of it blanked, and with all of it blanked
def read_games(teacher, out, pictures, title, step):
    for blanked, shown, noted in (("", True, True), ("_NOTES_BLANKED", True, False), ("_BLANKED", False, False)):
        turns = zip(*(played(teacher.player, teacher.see, shown, noted, teacher.turns, nothing_yet(len(some)), teacher.own[some], *teacher.data.photo(some)) for some in pictures.split(READ_TOGETHER)))
        for turn, batches in enumerate(turns, 1):
            builds, ended = zip(*batches)
            name = title + blanked
            said = scored(teacher, together(builds), pictures, torch.cat(ended), f"{name} after turn {turn}", step)
            folder = out / f"{name}_turn_{turn}"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save({title: said}, folder / f"{step}.pt")


def read_and_save(teacher, out, titles, step):
    for title, some in titles:
        read_games(teacher, out, some, title, step)
    torch.save(dict(player=teacher.player.state_dict(), step=step, names=teacher.data.names), out / f"{step}.pt")


# box: A quick look at a run learning a few photos by heart: the whole game from an empty scene on them, scored after every turn
def glanced(teacher, pictures, step):
    kept = played(teacher.player, teacher.see, True, True, teacher.turns, nothing_yet(len(pictures)), teacher.own[pictures], *teacher.data.photo(pictures))
    own = [scored(teacher, build, pictures, ended, f"GLANCE after turn {turn}", step)["own"] for turn, (build, ended) in enumerate(kept, 1)]
    return own[-1][(teacher.data.kind[teacher.data.rows_of(pictures)[0]] > 0).cpu()].mean().item()


def shares(player, parts):
    last = [*player.meet[-1].parameters(), *player.blocks[-1].parameters()]
    pulled = {k: torch.stack([x.norm() for x in torch.autograd.grad(v, last, retain_graph=True, allow_unused=True, materialize_grads=True)]).norm().item() for k, v in parts.items()}
    return ", ".join(f"{k} {100 * v / sum(pulled.values()):.1f}%" for k, v in pulled.items())


def main(lessons, begun_from, out, steps, at_once, taught, turns, seed, reads, *starts):
    assert reads in ("reads", "by_heart", "speed") and starts and set(starts) <= {"empty", "nudged"}
    began, out, (steps, at_once, taught, turns, seed) = time.time(), Path(out), map(int, (steps, at_once, taught, turns, seed))
    data = Lessons([lessons], [taught], "kind_dinov3")
    torch.manual_seed(seed)
    player = Player(begun_from, data.notes[0][1].shape[-1]).cuda()
    teacher = Teacher(data, player, Eyes(), turns, IN_PLAY * at_once, starts)
    highest = RATE / 2 * (at_once / RATE_FOR) ** .5
    fast = torch.optim.AdamW(player.parameters(), lr=highest, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, highest, steps, pct_start=.05)
    seen, unseen = torch.linspace(0, taught - 1, min(READ_ON, taught)).round().long().cuda(), torch.arange(taught, len(data.names), device="cuda")[-READ_ON:]
    titles = [(title, some) for title, some in (("TAUGHT", seen), ("UNSEEN", unseen)) if len(some)]
    for title, some in titles:
        scored(teacher, teacher.true_scene(some), some, some < 0, f"{title}, the truth itself", 0)
    print(f"{taught} photos taught, {len(data.names) - taught} not, ready in {time.time() - began:.0f}s", flush=True)
    if reads == "reads":
        read_and_save(teacher, out, titles, 0)
    if reads == "by_heart":
        glanced(teacher, seen, 0)
    begun, warm = time.time(), 0
    for step in range(1, steps + 1):
        clock.on = told = step in (1, 10, 50, 100) or step % 250 == 0
        clock.spent.clear()
        parts = teacher.turn(torch.randperm(IN_PLAY * at_once, device="cuda")[:at_once])
        weighed = {name: PULLS[name] * lesson for name, lesson in parts.items()}
        if step in (1, 10, 50, 100, 1000, steps // 2, steps):
            print(f"PULL step {step} by lesson {shares(player, weighed)}", flush=True)
        with clock("learning"):
            fast.zero_grad()
            sum(weighed.values()).backward()
            nn.utils.clip_grad_norm_(player.parameters(), 1., error_if_nonfinite=True)
            fast.step(), rate.step()
        if told:
            print(f"step {step} " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()) + f" | {at_once * (step - warm) / (time.time() - begun):.0f} turns a second, this step in ms: " + ", ".join(f"{k} {1000 * v:.0f}" for k, v in clock.spent.items()) + f" | {teacher.told}, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step == 2:
            begun, warm = time.time(), 2
        known = reads == "by_heart" and step % GLANCE == 0 and glanced(teacher, seen, step) >= BY_HEART
        if known or reads != "speed" and step == steps or reads == "reads" and step % math.ceil(steps / READS) == 0:
            read_and_save(teacher, out, titles, step)
        if known:
            break
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
