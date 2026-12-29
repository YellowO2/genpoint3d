# The player: one network that builds a photo's simple shapes with an engine's tools: it looks at its own drawing beside the photo with the same eyes, and adds, swaps, moves, resizes, turns, presses and drops shapes turn after turn until it says done; taught the right next moves from any state of play: python -m genpoint3d.model.player <lessons.pt> <out folder> <steps> <games a step> <photos taught> <turns a game> <seed> <what games start from: empty, spoilt, or both; and steady for the fit of a few photos: one rate, no decay>
import itertools
import math
import sys
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from transformers import DINOv3ViTModel

from genpoint3d.inputs.dinov3_notes import WEIGHTS, dinov3_notes
from genpoint3d.model.patch_shapes import BANDS, SIZE_RANGE, waves
from genpoint3d.model.scene import DRAWN_SIDE, MOVES, PICTURE_SIDE, SPOTS_TO_STAND, Build, drawn, form_stood, moved, painted, picture_rays, standing_spots, swapped, written
from genpoint3d.model.shape_slots import SIZE, squashed, superfrustum, turn_from_6d
from genpoint3d.model.simple_shapes import FORMS, SIDE, WIDTH, Block, cells, ending, kind_starts, two
from genpoint3d.model.whole_picture import LAYERS, QUESTIONS, RATE, Lessons, Whole, bearing, mismarked, told_forms

STANDS, READ_AT, FINE, WAVES, FARTHEST_MOVE = len(SPOTS_TO_STAND), (1, 5), 2 * SIDE, 1 + 2 * BANDS, 2.
POOL, BLIND, OFF, FACING, NO_GAIN, HELD, MARKED, WRITINGS, FORM_COUNTS = 64, 16, .1, .8, .02, 2., 2., 24, (1., .25, 2.)
DINOV3, LOOKED_AT, READ_ON, READS, READ_TOGETHER = "dinov3at18_", 18, 200, 8, 16
BOX, ROD, BALL, CONE, DISC = range(len(FORMS))
HANDS, HAND_TOLD, APART_BY, STOOD_NEAR = 1, 10, 1., .5
READ_RAYS = torch.arange(DRAWN_SIDE ** 2).view(SIDE, DRAWN_SIDE // SIDE, SIDE, -1)[:, READ_AT][..., READ_AT].permute(0, 2, 1, 3).flatten()
PULLS = dict(add=.25, mend=.25, kind=4., keep=2.5, hand=2.5, done=1., wrong=1., marks=1., go=1.)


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


def quiet(wide):
    layers = two(wide)
    nn.init.zeros_(layers[-1].weight), nn.init.zeros_(layers[-1].bias)
    return layers


# box: The same eyes for the photo and for its own drawing: DINOv3, frozen, its notes at layer 18
class Eyes:
    def __init__(self):
        self.model = DINOv3ViTModel.from_pretrained(WEIGHTS, local_files_only=True).cuda().eval()
        self.model.model.layer = self.model.model.layer[:LOOKED_AT]

    def __call__(self, pictures):
        grow = PICTURE_SIDE // DRAWN_SIDE
        with torch.autocast("cuda", torch.bfloat16):
            return dinov3_notes(self.model, pictures.repeat_interleave(grow, 1).repeat_interleave(grow, 2), {DINOV3: LOOKED_AT})[DINOV3].flatten(1, 2).float().clone()


# box: The hand: beside the shapes that stand, the player holds one empty card a turn, the only one that may add
def hand(there):
    return ~there & ((~there).cumsum(-1) <= HANDS)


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


# box: The player: the block-out's network, but its cards are the shapes that stand and one empty hand; it reads each shape as it stands, and the view: the photo and the drawing of the same patch are joined side by side into one entry; in every layer the entries meet, every shape marks its patches of the photo, then the shapes look at them, mostly there, and the player itself at all, then at each other; it says what looks wrong in every patch of the view, the kind and the moves for every shape, which to drop or add, where to stand next, and done
class Player(Whole):
    def __init__(self, *lens_and_deep, beside):
        super().__init__(*lens_and_deep, kind_starts, beside, own_look=True, marks=True)
        assert STANDS == 1
        self.now, self.look, self.pair, self.whose, self.me = quiet(17 + 4 * WAVES), Look(beside), two(2 * WIDTH), nn.Linear(WIDTH, WIDTH), nn.Parameter(torch.randn(1, WIDTH) * .02)
        self.empty, self.begin = nn.Parameter(torch.randn(HANDS, WIDTH) * .02), nn.Parameter(torch.tensor([0., 0., math.log(1 / 4), 0.]))
        self.meet, self.fix, self.go, self.looks_wrong = nn.ModuleList(Block() for _ in range(LAYERS)), ending(sum(MOVES.values())), ending(STANDS + 1), ending(1)

    def turn(self, notes, points, lens, build, view):
        with torch.autocast("cuda", torch.bfloat16):
            wide, told = self.patches(notes, points, lens)
            middles = self.flat.mean(1).expand(len(lens), -1, -1)
            put = torch.cat([build.place[..., :2] / wide, build.place[..., 2:3] - wide.log(), (build.place[..., 3:] - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)
            shapes = self.now(torch.cat([build.raw[..., :8], turn_from_6d(build.raw[..., 8:14]).flatten(-2), waves(put)], -1)) * build.there[..., None]
            cards = torch.where(build.there[..., None], self.questions + shapes, self.empty[((~build.there).cumsum(-1) - 1).clamp(0, HANDS - 1)])
            in_play = nn.functional.pad(build.there | hand(build.there), (0, 1), value=True)
            seen = nn.functional.pad(cards, (0, 0, 0, 1))[torch.arange(len(lens), device=lens.device)[:, None], view.first]
            before = self.look(self, view, middles) + self.whose(seen.unflatten(1, (SIDE ** 2, -1)).mean(2))
            both, x = self.pair(torch.cat([told, before], -1)), torch.cat([cards, self.me.expand(len(lens), -1, -1)], 1)
            marks = []
            for meet, look in zip(self.meet, self.blocks):
                both = meet(both)
                marks.append(self.marked(x[:, :QUESTIONS], self.marks[1](both).transpose(1, 2) / WIDTH ** .5))
                x = look(x, both, nn.functional.pad(marks[-1][:, :, 0], (0, 0, 0, 1), value=100.), in_play)
            go = self.go(x[:, -1]).float()
            return self.answers(x, wide), FARTHEST_MOVE * squashed(self.fix(x[:, :QUESTIONS]).float() / FARTHEST_MOVE), go[:, :-1], go[:, -1], self.looks_wrong(both)[..., 0].float(), torch.cat(marks, 2).float()

    def rays(self, flat, lens):
        return flat * (self.lens_off / lens)[:, None, None]


# box: Pi4's rough points seen from where the player stands: the nearest point in every fine square of the view
def sketched(player, points, lens, looks, eyes):
    wide = (player.lens_off / lens)[:, None, None]
    at = torch.cat([points[..., :2] * player.lens_off, points[..., 2:]], -1).flatten(1, 2)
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
    def of(cls, player, points, lens):
        looks, eyes, ways = standing_spots(points[..., 2].flatten(1).median(1).values, player.rays(picture_rays().cuda(), lens))
        return cls(looks, eyes, ways, sketched(player, points, lens, looks, eyes))

    # box: The build drawn once from every spot: what each patch reads of it, and the picture for the eyes
    def drawing(self, build):
        first, far, faces = drawn(build, self.eyes, self.ways)
        return first[..., READ_RAYS], far[..., READ_RAYS], faces[..., READ_RAYS, :], painted(first, faces)

    def view(self, see, stand, drawing, shown):
        b = torch.arange(len(stand), device=stand.device)
        first, far, faces, picture = (x[b, stand] for x in drawing)
        with clock("eyes"):
            notes = torch.zeros(len(stand), SIDE ** 2, see.model.config.hidden_size, device=stand.device)
            if shown.any():
                notes[shown] = see(picture[shown])
        return View(stand, self.eyes[b, stand], self.ways[b, stand][:, READ_RAYS], first, far, faces, self.sketch[b, stand], notes).blanked(~shown)


def nothing_yet(many):
    raw = torch.zeros(many, QUESTIONS, 14, device="cuda")
    raw[..., 8], raw[..., 12] = 1, 1
    return Build(raw, torch.zeros(many, QUESTIONS, 4, device="cuda"), torch.zeros(many, QUESTIONS, dtype=torch.bool, device="cuda"))


# box: Add: a shape of one kind from the menu, put where it is said to stand
def added(said, kind):
    raws, _, place, _ = said
    return written(raws.gather(2, kind[..., None, None].expand(-1, -1, 1, 17))[:, :, 0], place)


# box: What the tools make of the build when every shape is of these kinds: those that stand are swapped to it and moved, the hand's is added
def tools_used(build, said, amounts, kind):
    held = moved(Build(swapped(build.raw, kind), build.place, build.there), amounts)
    return [torch.where(build.there[..., None], old, new) for old, new in zip(held, added(said, kind))]


# box: One turn's end: shapes not believed in are dropped, and the hand's stands if it is; done leaves the build as it stands
def after_turn(build, said, amounts, done):
    raw, place = tools_used(build, said, amounts, said[1].argmax(-1))
    ends = done[:, None]
    return Build(torch.where(ends[..., None], build.raw, raw), torch.where(ends[..., None], build.place, place), torch.where(ends, build.there, (said[3] > 0) & (build.there | hand(build.there))))


# box: The whole game on photos: look, use the tools and go, turn after turn, until done, with the build kept after every turn
@torch.no_grad()
def played(player, see, shown, turns, build, *photo):
    around, stand = Around.of(player, *photo[1:]), torch.zeros(len(photo[2]), dtype=torch.long, device="cuda")
    ended, kept = stand < 0, []
    for _ in range(turns):
        said, amounts, go, done, *_ = player.turn(*photo, build, around.view(see, stand, around.drawing(build), torch.full_like(ended, shown)))
        ended = ended | (done > 0) & build.there.any(-1)
        build, stand = after_turn(build, said, amounts, ended), go.argmax(-1)
        kept.append((build, ended))
    return kept


# box: What truly looks wrong: a line of sight meets something in only one of the build and the truth, or not as far off, or facing another way
def wrong(far, faces, true_far, true_faces):
    near = (far / true_far).nan_to_num(1.).log().abs() < OFF
    return ((far.isfinite() != true_far.isfinite()) | far.isfinite() & (~near | ((faces * true_faces).sum(-1) < FACING))).float()


# box: The true shapes as the player would write them, each in every way that gives the very same shape: a box on any of its sides, a rod or disc either way up; a round one is spun, and a ball turned, to whatever stands
class Truth:
    def __init__(self, data):
        middle = data.middle + data.half[:, None] * data.at
        outer, dilate = (data.knobs[:, :3] + 2 * data.knobs[:, 4:5]) * data.half[:, None], data.knobs[:, 4] * data.half
        size, deep, self.form = outer.amax(-1), middle[:, 2], data.form
        assert (data.knobs[~data.huge, 6:] == 0).all()
        swaps = [torch.eye(3)[list(order)] * torch.tensor(signs) for order in itertools.permutations(range(3)) for signs in itertools.product((1., -1.), repeat=3)]
        any_side = torch.stack([one for one in swaps if one.det() > 0]).cuda()
        either_way = torch.eye(3, device="cuda").repeat(WRITINGS, 1, 1)
        upright, either_way[1::2] = either_way.clone(), torch.diag(torch.tensor([1., -1., -1.], device="cuda"))
        own = torch.stack([any_side, either_way, upright, upright, either_way])[self.form]
        sides = torch.einsum("rgij,ri->rgj", own.abs(), outer / size[:, None])
        inner = (sides / SIZE).log() / SIZE_RANGE
        press = torch.stack([2 * data.knobs[:, 3] - 1, 4 * dilate / outer.amin(-1) - 1, data.knobs[:, 5] - 1, torch.zeros_like(size), torch.full_like(size, -1.)], -1)
        turns = data.turns[:, None] @ own
        self.raw = torch.cat([SIZE_RANGE * inner / (1 - inner ** 2).sqrt(), press[:, None].expand(-1, WRITINGS, -1), turns[..., 0], turns[..., 1]], -1)
        self.place = torch.stack([middle[:, 0] / deep, middle[:, 1] / deep, (size / deep).log(), deep.log()], -1)

    # box: The nearest right writing of a true shape to a shape that stands
    @torch.no_grad()
    def nearest(self, raw, rows):
        want, stands, form = self.raw[rows], turn_from_6d(raw[..., None, 8:14]), self.form[rows][..., None, None, None]
        turns = turn_from_6d(want[..., 8:14])
        lean = turns.transpose(-1, -2) @ stands
        spin = torch.atan2(lean[..., 1, 0] - lean[..., 0, 1], lean[..., 0, 0] + lean[..., 1, 1])[..., None]
        x, y = turns[..., 0], turns[..., 1]
        spun = torch.stack([spin.cos() * x + spin.sin() * y, spin.cos() * y - spin.sin() * x, turns[..., 2]], -1)
        turns = torch.where(form == BALL, stands.expand_as(turns), torch.where(form == BOX, turns, spun))
        want = torch.cat([want[..., :8], turns[..., 0], turns[..., 1]], -1)
        best = form_off(raw[..., None, :], want).argmin(-1)
        return want.gather(-2, best[..., None, None].expand(*best.shape, 1, 14))[..., 0, :]

    def off(self, raw, place, want, rows):
        stands = self.place[rows]
        apart = place - stands
        return form_off(raw, want) + bearing(torch.stack([apart[..., :2].norm(dim=-1) / stands[..., 2].exp(), apart[..., 2].abs(), apart[..., 3].abs()], -1))

    def build(self, rows):
        return Build(self.raw[rows, 0], self.place[rows], torch.ones_like(rows, dtype=torch.bool))


def form_off(raw, want):
    sides, press, turn = FORM_COUNTS
    return sides * (raw[..., :3] - want[..., :3]).abs().sum(-1) + press * (raw[..., 3:8] - want[..., 3:8]).abs().sum(-1) + turn * (turn_from_6d(raw[..., 8:14]) - turn_from_6d(want[..., 8:14])).abs().mean((-1, -2))


# box: Photos the player is in the middle of: how each is built so far, where it stands, turns left, and the build drawn from every spot
@dataclass
class Games:
    pictures: torch.Tensor
    raw: torch.Tensor
    place: torch.Tensor
    there: torch.Tensor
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
        return Build(self.raw, self.place, self.there)


# box: The floor is left out for now: the photo shows it, the player neither builds it nor is graded on it
class Teacher:
    def __init__(self, data, player, see, turns, starts):
        data.of_picture = [rows[~data.huge[rows]] for rows in data.of_picture]
        assert min(map(len, data.of_picture)) > 0
        self.data, self.player, self.see, self.turns, self.starts, self.truth = data, player, see, turns, starts, Truth(data)
        self.true_far, self.true_faces = map(torch.cat, zip(*(self.truth_of(some) for some in torch.arange(data.taught, device="cuda").split(16))))
        self.hands = deque(maxlen=HAND_TOLD)
        self.games = Games(*(torch.cat(x) for x in zip(*(vars(self.dealt(some)).values() for some in torch.randint(data.taught, (POOL,), device="cuda").split(16)))))

    def around(self, pictures):
        return Around.of(self.player, self.data.points[pictures], self.data.lens[pictures])

    def true_scene(self, pictures):
        rows, batch = self.data.rows_of(pictures)
        slots = torch.rand(len(pictures), QUESTIONS, device="cuda").argsort(-1)[batch, self.data.within[rows]]
        build, true = nothing_yet(len(pictures)), self.truth.build(rows)
        for held, right in zip(vars(build).values(), vars(true).values()):
            held[batch, slots] = right
        return build

    # box: The truth, drawn once from every spot around its photo
    def truth_of(self, pictures):
        around = self.around(pictures)
        return [x.half() for x in around.drawing(self.true_scene(pictures))[1:3]]

    def looks_wrong(self, games):
        return wrong(games.far, games.faces, self.true_far[games.pictures].float(), self.true_faces[games.pictures].float())

    # box: A true scene spoilt a little or a lot: shapes of the wrong kind, moved, resized, turned and pressed
    def spoilt(self, pictures):
        build, many = self.true_scene(pictures), len(pictures)
        rand = lambda *size: torch.rand(many, *size, device="cuda")
        other = torch.where(rand(QUESTIONS) < .5, torch.randint(len(FORMS), (many, QUESTIONS), device="cuda"), form_stood(build.raw))
        far = torch.tensor([.7] * 2 + [.3] + [.4] + [.6] * 3 + [.4] * 3 + [.4] * 5, device="cuda")
        return Build(*moved(Build(swapped(build.raw, other), build.place, build.there), torch.randn(many, QUESTIONS, len(far), device="cuda") * far * rand(1, 1)), build.there)

    def begun(self, pictures):
        empty, spoilt = nothing_yet(len(pictures)), self.spoilt(pictures)
        use = torch.tensor([start == "spoilt" for start in self.starts], device="cuda")[torch.randint(len(self.starts), (len(pictures),), device="cuda")]
        return Build(*(torch.where(use.view(-1, *(1,) * (one.dim() - 1)), one, other) for one, other in zip(vars(spoilt).values(), vars(empty).values())))

    @torch.no_grad()
    def dealt(self, pictures):
        build, around, left = self.begun(pictures), self.around(pictures), torch.randint(1, self.turns + 1, (len(pictures),), device="cuda")
        return Games(pictures, *vars(build).values(), left * 0, left, *around.drawing(build))

    # box: One to one: every shape that stands is given a true shape, the nearest, with marks whose patches fit best, and the hand the one of those still missing that is nearest what it said; the rest wait for a later turn
    @torch.no_grad()
    def paired(self, sure, there, cards, raw, place, rows, batch, marks=None):
        every = rows[:, None].expand(-1, QUESTIONS)
        off = self.truth.off(raw, place, self.truth.nearest(raw, every), every)
        cost = off - sure[batch] - HELD * there[batch]
        cost = (cost if marks is None else cost + MARKED * mismarked(marks[batch, :, -1], self.data.patches_of(rows)[:, None])).cpu()
        batch, cards, pairs = batch.cpu(), cards.cpu(), []
        for k in range(len(there)):
            mine, own = (batch == k).nonzero()[:, 0], cards[k].nonzero()[:, 0]
            true, card = map(torch.from_numpy, linear_sum_assignment(cost[mine][:, own].numpy()))
            pairs.append(torch.stack([mine[true], k * QUESTIONS + own[card]]))
        return torch.cat(pairs, 1).cuda()

    # box: How sure the hand is over the last steps, where a shape is missing and where all stand, and how many stand after the turn for each true one
    def hand_told(self):
        missing, stood, after = zip(*self.hands)
        return [sum(x) / max(len(x), 1) for x in (sum(missing, []), sum(stood, []), after)]

    # box: The lesson, one turn of games in play: the true kind, the right moves with the tools from what stands, which shapes to keep, which patches of the photo are each one's, where to go, done, and what looks wrong; a game that ends makes room for a new one, drawn in the same go
    def turn(self, some):
        games, data, player, b = self.games[some], self.data, self.player, torch.arange(len(some), device="cuda")
        with clock("data"):
            photo, (rows, batch) = data.photo(games.pictures), data.rows_of(games.pictures)
        build, before, old, empty = games.build(), self.looks_wrong(games), games.there, hand(games.there)
        with clock("sketch"):
            around = self.around(games.pictures)
        view = around.view(self.see, games.stand, (games.first, games.far, games.faces, games.picture), some >= BLIND)
        with clock("network"):
            said, amounts, go, done, looks_wrong, marks = player.turn(*photo, build, view)
        with clock("pairing"):
            kind = self.truth.form[rows][:, None].expand(-1, QUESTIONS)
            raw, place = tools_used(build[batch], [x[batch] for x in said], amounts[batch], kind)
            taught, which = self.paired(said[3].sigmoid(), old, old | empty, raw, place, rows, batch, marks)
            waiting = torch.bincount(batch, minlength=len(some)) - torch.bincount(batch[taught], minlength=len(some))
            rows, batch, raw, place, kind = (x[taught] for x in (rows, batch, raw, place, kind))
        with clock("lessons"):
            r, q = torch.arange(len(rows), device="cuda"), which % QUESTIONS
            held, raw, place, stood = old[batch, q], raw[r, q], place[r, q], build.raw[batch, q]
            want = self.truth.nearest(torch.where(held[:, None], swapped(stood, kind[:, 0]), raw), rows)
            missed, was = self.truth.off(raw, place, want, rows), self.truth.off(stood, build.place[batch, q], want, rows)
            right = torch.zeros_like(old).view(-1).index_fill_(0, which, True).view_as(old)
            gains = torch.zeros(len(some), device="cuda").index_add_(0, batch, (~held | (missed < (1 - NO_GAIN) * was)).float())
            finished = (gains + waiting == 0) & ~(old & ~right).any(-1)
            parts = {name: these.float().mean() * missed[these].mean() for name, these in (("mend", held), ("add", ~held)) if these.any()}
            each = bce(said[3], right.float(), reduction="none")
            parts |= {name: each[these].mean() for name, these in (("keep", old), ("hand", empty)) if these.any()}
            self.told = "miss a shape " + " ".join(f"{name} {missed[these].mean():.2f}" for name, these in (("mend", held), ("add", ~held)) if these.any()) + f", standing {old.sum(-1).float().mean():.1f} a game, at most {old.sum(-1).max()}"
            parts |= dict(kind=nn.functional.cross_entropy(said[1].flatten(0, 1)[which], kind[:, 0]), done=bce(done, finished.float()),
                          wrong=bce(looks_wrong, before[b, games.stand].unflatten(-1, (SIDE ** 2, -1)).mean(-1)), marks=mismarked(marks.flatten(0, 1)[which], data.patches_of(rows)[:, None]).mean())
        with clock("new games"), torch.no_grad():
            ends = (done > 0) & old.any(-1)
            self.hands.append((said[3][empty & right].tolist(), said[3][empty & ~right].tolist(), after_turn(build, said, amounts, done > torch.inf).there.sum().item() / (len(rows) + waiting.sum().item())))
            over, after, fresh = ends | (games.left <= 1), after_turn(build, said, amounts, ends), torch.randint(data.taught, (len(some),), device="cuda")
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
    _, which = teacher.paired(build.there.float(), build.there, torch.ones_like(build.there), build.raw[batch], build.place[batch], rows, batch)
    mine, true = Build(*(x.flatten(0, 1)[which] for x in vars(build).values())), teacher.truth.build(rows)
    there, off = mine.there, (mine.place - true.place).abs()
    stands, form = (torch.where(there, x, 0.) for x in shared(mine, true))
    names, told = form_stood(mine.raw), lambda x: f"{100 * x[there].median():.0f}%"
    print(f"SCORE step {step} {title}: overlap where it stands {stands.mean():.3f}, middles put together {form.mean():.3f} | built {100 * there.float().mean():.0f}%, extra a photo {(build.there.sum() - there.sum()) / len(pictures):.2f}, done {100 * ended.float().mean():.0f}%"
          + (f" | sideways {told(off[:, :2].norm(dim=-1) / true.place[:, 2].exp())} size {told(off[:, 2])} distance {told(off[:, 3])}" if there.any() else "") + f" | kind {told_forms(data.form[rows], names, there)} | overlap by kind " + " ".join(f"{name} {stands[of].mean():.2f}" for j, name in enumerate(FORMS) if (of := data.form[rows] == j).any()), flush=True)
    raws = torch.nn.functional.pad(build.raw, (0, 3))[:, :, None]
    return {k: v.flatten(0, 1).cpu() for k, v in dict(raws=raws, sures=raws[..., 0], place=build.place, exists=2. * build.there - 1).items()} | dict(which=which.cpu(), rows=rows.cpu(), pictures=pictures.cpu(), stands=stands.cpu(), ended=ended.cpu())


def together(builds):
    return Build(*(torch.cat(x) for x in zip(*(vars(build).values() for build in builds))))


# box: The whole game from an empty scene, scored after every turn, with its drawing shown and with it blanked
def read_games(teacher, out, pictures, title, step):
    for shown in (True, False):
        turns = zip(*(played(teacher.player, teacher.see, shown, teacher.turns, nothing_yet(len(some)), *teacher.data.photo(some)) for some in pictures.split(READ_TOGETHER)))
        for turn, batches in enumerate(turns, 1):
            builds, ended = zip(*batches)
            name = title + ("" if shown else "_BLANKED")
            said = scored(teacher, together(builds), pictures, torch.cat(ended), f"{name} after turn {turn}", step)
            folder = out / f"{name}_turn_{turn}"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save({title: said}, folder / f"{step}.pt")


def shares(player, parts):
    last = [*player.meet[-1].parameters(), *player.blocks[-1].parameters()]
    pulled = {k: torch.stack([x.norm() for x in torch.autograd.grad(v, last, retain_graph=True, allow_unused=True, materialize_grads=True)]).norm().item() for k, v in parts.items()}
    return ", ".join(f"{k} {100 * v / sum(pulled.values()):.0f}%" for k, v in pulled.items())


def main(lessons, out, steps, at_once, taught, turns, seed, *words):
    starts, steady = [word for word in words if word != "steady"], "steady" in words
    assert starts and set(starts) <= {"empty", "spoilt"}
    began, out, (steps, at_once, taught, turns, seed) = time.time(), Path(out), map(int, (steps, at_once, taught, turns, seed))
    data = Lessons(lessons, taught, "kind_dinov3")
    deep = data.place[data.picture < taught, 3]
    torch.manual_seed(seed)
    player = Player(deep.mean(), deep.std(), (data.lens / data.true_lens)[:taught].median(), beside=data.beside.shape[-1]).cuda()
    teacher = Teacher(data, player, Eyes(), turns, starts)
    fast = torch.optim.AdamW(player.parameters(), lr=RATE, weight_decay=0. if steady else .05)
    rate = torch.optim.lr_scheduler.ConstantLR(fast, 1.) if steady else torch.optim.lr_scheduler.OneCycleLR(fast, RATE, steps, pct_start=.05)
    seen, unseen = torch.linspace(0, taught - 1, min(READ_ON, taught)).round().long().cuda(), torch.arange(taught, len(data.names), device="cuda")[-READ_ON:]
    for title, some in (("TAUGHT", seen), ("UNSEEN", unseen)):
        if len(some):
            scored(teacher, teacher.true_scene(some), some, some < 0, f"{title}, the truth itself", 0)
    print(f"{taught} photos taught, {len(data.names) - taught} not, ready in {time.time() - began:.0f}s", flush=True)
    begun = time.time()
    for step in range(1, steps + 1):
        clock.on = told = step in (1, 10, 50, 100) or step % 250 == 0
        clock.spent.clear()
        parts = teacher.turn(torch.randperm(POOL, device="cuda")[:at_once])
        weighed = {name: PULLS[name] * lesson for name, lesson in parts.items()}
        if step in (1, 100, 1000, steps // 2, steps):
            print(f"PULL step {step} by lesson {shares(player, weighed)}", flush=True)
        with clock("learning"):
            fast.zero_grad()
            sum(weighed.values()).backward()
            nn.utils.clip_grad_norm_(player.parameters(), 1., error_if_nonfinite=True)
            fast.step(), rate.step()
        if told:
            missing, stood, after = teacher.hand_told()
            print(f"step {step} " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()) + f" | {at_once * step / (time.time() - begun):.0f} turns a second, this step in ms: " + ", ".join(f"{k} {1000 * v:.0f}" for k, v in clock.spent.items()) + f" | {teacher.told}, the hand's surety over the last {len(teacher.hands)} steps where one is missing {missing:+.2f}, where all stand {stood:+.2f}, standing after the turn {after:.2f} for each true one, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            assert not steady or step != 100 or missing - stood > APART_BY and abs(after - 1) < STOOD_NEAR, "the hand does not know when to add"
        if step % math.ceil(steps / READS) == 0 or step == steps:
            for title, some in (("TAUGHT", seen), ("UNSEEN", unseen)):
                if len(some):
                    read_games(teacher, out, some, title, step)
            torch.save(dict(player=player.state_dict(), step=step, names=data.names), out / f"{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
