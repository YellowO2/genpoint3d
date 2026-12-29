# The player: one network that builds a photo's simple shapes turn after turn: it looks at what stands so far from where it stands, beside the photo or Pi4's rough points, and adds, mends and drops many shapes a turn until done; taught the right next moves from any state of play: python -m genpoint3d.model.player <lessons.pt> <out folder> <steps> <games a step> <photos taught> <1 shows it the drawing, 0 blanks it> <turns a game> <seed> <what games start from: pushed, empty, spoilt, or more of them>
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from genpoint3d.model.patch_shapes import BANDS, waves
from genpoint3d.model.scene import MOVES, SPOTS_TO_STAND, Build, drawn, moved, standing_spots, stands_at, turn_from_6d, written
from genpoint3d.model.shape_slots import squashed
from genpoint3d.model.simple_shapes import GUESSES, SIDE, WIDTH, ending, two
from genpoint3d.model.whole_picture import QUESTIONS, RATE, READ_EVERY, READ_ON, Lessons, Whole, bearing, matched, pulls, read

STANDS, RAYS, FINE, WAVES, FARTHEST_MOVE = len(SPOTS_TO_STAND), (0, 2, 8, 10), 2 * SIDE, 1 + 2 * BANDS, 2.
POOL, OFF, FACING, NO_GAIN, PUSHED, STANDS_RIGHT, BACK, STILL, PUSHES, MOST_PUSHED = 64, .1, .8, .01, (.5, 1.5), .1, .2, .1, 4, .5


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


# box: What lies before the player: the drawing of its build from where it stands, and Pi4's rough points as a faint sketch from the same place
@dataclass
class View:
    stand: torch.Tensor
    eye: torch.Tensor
    ways: torch.Tensor
    first: torch.Tensor
    far: torch.Tensor
    faces: torch.Tensor
    sketch: torch.Tensor

    def blanked(self):
        return View(self.stand, self.eye, self.ways, torch.full_like(self.first, -1), torch.full_like(self.far, torch.inf), torch.zeros_like(self.faces), self.sketch)


# box: Reads the view patch by patch: is a shape met, where, facing which way, and how far it is from the sketch
class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.at, self.stand = two(len(RAYS) * (6 * WAVES + 6) + 2 * WAVES), nn.Parameter(torch.randn(STANDS, WIDTH) * .02)

    def forward(self, player, view, middles):
        spots = [player.written(view.eye[:, None] + torch.where(far.isfinite(), far, 0)[..., None] * view.ways) * far.isfinite()[..., None] for far in (view.far, view.sketch)]
        met, sketched = view.far.isfinite(), view.sketch.isfinite()
        apart = torch.where(met & sketched, (view.far / view.sketch).nan_to_num(1.).log().clamp(-2, 2), 0)
        rays = torch.cat([*map(waves, spots), torch.stack([met, sketched, apart], -1), view.faces], -1).unflatten(1, (SIDE ** 2, -1)).flatten(-2)
        return self.at(torch.cat([rays, waves(middles)], -1)) + self.stand[view.stand][:, None]


# box: The player: the block-out's network and weights, which now also reads each of its shapes as it stands, and the view, and says what looks wrong in every patch of the view, a fix for every shape, which to drop or add, where to stand next, and done
class Player(Whole):
    def __init__(self, *lens_and_deep):
        super().__init__(*lens_and_deep)
        self.now, self.look, self.whose, self.me = quiet(17 + 4 * WAVES), Look(), nn.Linear(WIDTH, WIDTH), nn.Parameter(torch.randn(1, WIDTH) * .02)
        self.fix, self.go, self.mark = ending(sum(MOVES.values())), ending(STANDS + 1), ending(1)

    def turn(self, notes, points, lens, build, view):
        with torch.autocast("cuda", torch.bfloat16):
            wide, told = self.patches(notes, points, lens)
            middles = self.flat.mean(1).expand(len(lens), -1, -1)
            put = torch.cat([build.place[..., :2] / wide, build.place[..., 2:3] - wide.log(), (build.place[..., 3:] - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)
            shapes = self.now(torch.cat([build.raw[..., :8], turn_from_6d(build.raw[..., 8:14]).flatten(-2), waves(put)], -1)) * build.there[..., None]
            seen = nn.functional.pad(self.questions + shapes, (0, 0, 0, 1))[torch.arange(len(lens), device=lens.device)[:, None], view.first]
            before = self.look(self, view, middles) + self.whose(seen.unflatten(1, (SIDE ** 2, -1)).mean(2)) + (view.stand == 0)[:, None, None] * told
            x = torch.cat([self.questions + shapes, told, before, self.me.expand(len(lens), -1, -1)], 1)
            for block in self.blocks:
                x = block(x)
            go = self.go(x[:, -1]).float()
            return self.answers(x, wide), FARTHEST_MOVE * squashed(self.fix(x[:, :QUESTIONS]).float() / FARTHEST_MOVE), go[:, :-1], go[:, -1], self.mark(x[:, -1 - SIDE ** 2:-1])[..., 0].float()

    def rays(self, lens):
        return self.flat[:, RAYS].flatten(0, 1) * (self.lens_off / lens)[:, None, None]


# box: Pi4's rough points seen from where the player stands: the nearest point in every fine square of the view
def sketched(player, points, lens, looks, eyes):
    wide = (player.lens_off / lens)[:, None, None]
    at = torch.cat([points[..., :2] * player.lens_off, points[..., 2:]], -1).flatten(1, 2)
    own = torch.einsum("bsni,sij->bsnj", at[:, None] - eyes[:, :, None], looks)
    square = ((own[..., :2] / own[..., 2:].clamp_min(.05) / wide[..., None] + .5) * FINE).floor().long()
    column, row = square.unbind(-1)
    ray = ((row // 2) * SIDE + column // 2) * len(RAYS) + (row % 2) * 2 + column % 2
    inside = (own[..., 2] > .05) & (square >= 0).all(-1) & (square < FINE).all(-1)
    nothing = torch.full((*own.shape[:2], FINE ** 2 + 1), torch.inf, device=own.device)
    return nothing.scatter_reduce(2, torch.where(inside, ray, FINE ** 2), own.norm(dim=-1), "amin")[..., :-1]


# box: Every spot around one photo, and what Pi4's points look like from each
def around(player, points, lens):
    looks, eyes, ways = standing_spots(points[..., 2].flatten(1).median(1).values, player.rays(lens))
    return eyes, ways, sketched(player, points, lens, looks, eyes)


def view_from(stand, eyes, ways, sketch, drawing=None, build=None):
    b = torch.arange(len(stand), device=stand.device)
    first, far, faces = (x[b, stand] for x in drawing) if drawing else (x[:, 0] for x in drawn(build, eyes[b, stand][:, None], ways[b, stand][:, None]))
    return View(stand, eyes[b, stand], ways[b, stand], first, far, faces, sketch[b, stand])


def nothing_yet(many):
    raw = torch.zeros(many, QUESTIONS, 14, device="cuda")
    raw[..., 8], raw[..., 12] = 1, 1
    return Build(raw, torch.zeros(many, QUESTIONS, 4, device="cuda"), torch.zeros(many, QUESTIONS, dtype=torch.bool, device="cuda"))


# box: Add: every free question that says a shape is there puts its best guess where it says
def added(said):
    raws, sures, place, exists = said
    raw = raws.gather(2, sures.argmax(-1)[..., None, None].expand(-1, -1, 1, 17))[:, :, 0]
    return Build(*written(raw, place), exists > 0)


# box: One turn's end: shapes no longer believed in are dropped, the others are mended all at once, and new ones are added
def after_turn(build, said, amounts):
    (raw, place), new = moved(build, amounts), added(said)
    old = build.there[..., None]
    return Build(torch.where(old, raw, new.raw), torch.where(old, place, new.place), new.there)


def turns_read(turns):
    return [2 ** i for i in range(turns.bit_length()) if 2 ** i < turns] + [turns]


# box: The whole game on photos: look, add, mend, drop and go, turn after turn, with the build kept after some of the turns
@torch.no_grad()
def played(player, shown, turns, build, *photo):
    spots, stand, kept = around(player, *photo[1:]), torch.zeros(len(photo[2]), dtype=torch.long, device="cuda"), {}
    for turn in range(1, turns + 1):
        view = view_from(stand, *spots, build=build)
        said, amounts, go, _, _ = player.turn(*photo, build, view if shown else view.blanked())
        build, stand = after_turn(build, said, amounts), go.argmax(-1)
        if turn in turns_read(turns):
            kept[turn] = build
    return kept


def as_said(build):
    raws = nn.functional.pad(build.raw, (0, 3))[:, :, None].expand(-1, -1, GUESSES, -1)
    return raws, raws[..., 0] * 0, build.place, torch.where(build.there, 10., -10.)


# box: What truly looks wrong: a line of sight meets something in only one of the build and the truth, or not as far off, or facing another way
def wrong(far, faces, true_far, true_faces):
    near = (far / true_far).nan_to_num(1.).log().abs() < OFF
    return ((far.isfinite() != true_far.isfinite()) | far.isfinite() & (~near | ((faces * true_faces).sum(-1) < FACING))).float()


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

    def __getitem__(self, some):
        return Games(*(getattr(self, f.name)[some] for f in fields(self)))

    def __setitem__(self, some, new):
        for f in fields(self):
            getattr(self, f.name)[some] = getattr(new, f.name)

    def build(self):
        return Build(self.raw, self.place, self.there)


class Teacher:
    def __init__(self, data, player, turns, starts):
        self.data, self.player, self.turns, self.starts = data, player, turns, starts
        self.raw, self.place = written(data.fitted.float(), data.place[:, None].expand(-1, GUESSES, -1))
        self.truth = [torch.cat(x) for x in zip(*(self.truth_of(some) for some in torch.arange(len(data.names), device="cuda").split(16)))]
        self.games = Games(*(torch.cat(x) for x in zip(*(vars(self.dealt(some)).values() for some in torch.randint(data.taught, (POOL,), device="cuda").split(16)))))

    def rows_and_slots(self, pictures):
        rows, batch = self.data.rows_of(pictures)
        mix = torch.rand(len(pictures), QUESTIONS, device="cuda").argsort(-1)
        return rows, batch * QUESTIONS + mix[batch, self.data.within[rows]]

    def true_scene(self, pictures, rows, which, writing):
        build = nothing_yet(len(pictures))
        for held, right in ((build.raw, self.raw[rows, writing]), (build.place, self.place[rows, writing]), (build.there, True)):
            held.flatten(0, 1)[which] = right
        return build

    def any_writing(self, rows):
        return (torch.rand(len(rows), GUESSES, device="cuda") * self.data.right[rows]).argmax(-1)

    # box: The truth, drawn once from every spot around its photo
    def truth_of(self, pictures):
        rows, which = self.rows_and_slots(pictures)
        return drawn(self.true_scene(pictures, rows, which, self.data.right[rows].float().argmax(-1)), *self.spots(pictures))[1:]

    def spots(self, pictures):
        return around(self.player, *self.data.photo(pictures)[1:])[:2]

    def looks_wrong(self, games):
        return wrong(games.far, games.faces, *(x[games.pictures] for x in self.truth))

    # box: Rung 1: a true scene with one shape, or up to a share of them, pushed out of place, half to one and a half times its size away, any way
    def pushed(self, pictures, most):
        rows, which = self.rows_and_slots(pictures)
        build, many = self.true_scene(pictures, rows, which, self.any_writing(rows)), (len(pictures), QUESTIONS, 1)
        one, rand = torch.multinomial(build.there.float(), 1), lambda: torch.rand(many, device="cuda")
        these = (rand() < most * rand()[:, :1]).scatter(1, one[..., None], True)
        way = nn.functional.normalize(torch.randn(*many[:2], 3, device="cuda"), dim=-1) * (PUSHED[0] + (PUSHED[1] - PUSHED[0]) * rand()) * these
        push = torch.cat([way[..., :2], (way[..., 2:] * build.place[..., 2:3].exp()).clamp(-.7, .7)], -1)
        return Build(*moved(build, nn.functional.pad(push, (0, sum(MOVES.values()) - 3))), build.there), build, one[:, 0], rows, which

    # box: A true scene spoilt a little or a lot: shapes moved, resized, turned, bent, left out or doubled
    def spoilt(self, pictures):
        many = len(pictures)
        rows, which = self.rows_and_slots(pictures)
        build, rand = self.true_scene(pictures, rows, which, self.any_writing(rows)), lambda *size: torch.rand(many, *size, device="cuda")
        far = torch.tensor([.7] * 2 + [.3] + [.4] + [.6] * 3 + [.4] * 3 + [.4] * 5, device="cuda")
        raw, place = moved(build, torch.randn(many, QUESTIONS, len(far), device="cuda") * far * rand(1, 1) * (rand(QUESTIONS, 1) < rand(1, 1)))
        doubled = ~build.there & (rand(QUESTIONS) < .1)
        source = torch.where(doubled, torch.multinomial(build.there.float(), QUESTIONS, replacement=True), torch.arange(QUESTIONS, device="cuda"))
        b = torch.arange(many, device="cuda")[:, None]
        return Build(raw[b, source], place[b, source], doubled | build.there & (rand(QUESTIONS) > rand(1)))

    def begun(self, pictures):
        return {"pushed": lambda: self.pushed(pictures, MOST_PUSHED)[0], "empty": lambda: nothing_yet(len(pictures)), "spoilt": lambda: self.spoilt(pictures)}[self.starts[torch.randint(len(self.starts), ()).item()]]()

    # box: Games that begin: a start each, how many turns it lasts, and a first stand at the photo
    @torch.no_grad()
    def dealt(self, pictures):
        build, lasts = self.begun(pictures), torch.randint(1, self.turns + 1, (len(pictures),), device="cuda")
        return Games(pictures, *vars(build).values(), lasts * 0, lasts, *drawn(build, *self.spots(pictures)))

    # box: The right fix: the way from the shape to the true shape it is paired with, in the nearest of the ways that true shape can be written
    def far_from(self, raw, place, rows):
        want, stands = self.raw[rows], self.place[rows]
        off = (raw[:, None, :8] - want[..., :8]).abs().mean(-1) + (turn_from_6d(raw[:, None, 8:14]) - turn_from_6d(want[..., 8:14])).abs().mean((-1, -2))
        apart = place[:, None] - stands
        return off + bearing(torch.stack([apart[..., :2].norm(dim=-1) / stands[..., 2].exp(), apart[..., 2].abs(), apart[..., 3].abs()], -1))

    # box: The lesson, one turn of games in play: the right shapes to add, the right fixes with the shapes that stand wrong counting as much as those that stand right, which to keep, where to go and done, and what looks wrong
    def turn(self, shown, some):
        games, data, player = self.games[some], self.data, self.player
        with clock("data"):
            photo, (rows, batch) = data.photo(games.pictures), data.rows_of(games.pictures)
        build, before, old = games.build(), self.looks_wrong(games), games.there
        with clock("sketch"):
            eyes, ways, sketch = around(player, *photo[1:])
        view = view_from(games.stand, eyes, ways, sketch, drawing=(games.first, games.far, games.faces))
        with clock("network"):
            said, amounts, go, done, marks = player.turn(*photo, build, view if shown else view.blanked())
        with clock("pairing"):
            which = matched(data, [torch.where(old.view(*old.shape, *(1,) * (new.dim() - 2)), was, new) for was, new in zip(as_said(build), said)], rows, batch)
        with clock("drawing"), torch.no_grad():
            after = after_turn(build, said, amounts)
            games.raw, games.place, games.there = after.raw, after.place, after.there
            games.first, games.far, games.faces = drawn(after, eyes, ways)
        with clock("lessons"):
            left, mended, parts = self.looks_wrong(games).mean(-1), old.flatten()[which], {}
            fixed, stood = ([x.flatten(0, 1)[which[mended]] for x in both] for both in (moved(build, amounts), (build.raw, build.place)))
            if mended.any():
                with torch.no_grad():
                    off, nearest = (self.far_from(*stood, rows[mended]) + 1e3 * ~data.right[rows[mended]]).min(-1)
                missed = self.far_from(*fixed, rows[mended]).gather(1, nearest[:, None])[:, 0]
                parts = {name: missed[these].mean() for name, these in (("mend", off > STANDS_RIGHT), ("leave", off <= STANDS_RIGHT)) if these.any()}
            if not mended.all():
                new = pulls(data, said, rows[~mended], which[~mended])
                parts["add"] = (~mended).float().mean() * (new["answer"] + new["sure"] + new["place"])
            seen = before[torch.arange(len(some), device="cuda"), view.stand].unflatten(-1, (SIDE ** 2, -1)).mean(-1)
            parts |= dict(keep=bce(said[3], torch.zeros_like(said[3]).view(-1).index_fill_(0, which, 1.).view_as(said[3])), go=bce(go, left),
                          done=bce(done, (left.mean(-1) > (1 - NO_GAIN) * before.mean((-1, -2))).float()), marks=bce(marks, seen))
            anywhere = torch.randint(STANDS, games.stand.shape, device="cuda")
            games.stand, games.left = torch.where(torch.rand_like(done) < .5, go.detach().argmax(-1), anywhere), games.left - 1
            self.games[some] = games
        with clock("new games"):
            ended = some[games.left <= 0]
            if len(ended):
                self.games[ended] = self.dealt(torch.randint(data.taught, (len(ended),), device="cuda"))
        return parts, dict(before=before.mean(), after=left.mean())


def together(builds):
    return Build(*(torch.cat(x) for x in zip(*(vars(build).values() for build in builds))))


# box: Rung 1's score: how far, in its own size, the pushed shape stands from its place before and after the turns, and how far the player moved the shapes that stood right
@torch.no_grad()
def read_pushed(teacher, shown, pictures, title, step):
    kept, some = [], pictures.repeat(PUSHES).split(16)
    with torch.random.fork_rng():
        torch.manual_seed(1)
        for photos in some:
            start, *rest = teacher.pushed(photos, 0)
            kept.append((*rest, {0: start} | played(teacher.player, shown, teacher.turns, start, *teacher.data.photo(photos))))
    homes, ones, rows, whiches, games = zip(*kept)
    home, one, rows, which = together(homes), torch.cat(ones), torch.cat(rows), torch.cat([x + 16 * QUESTIONS * i for i, x in enumerate(whiches)])
    builds, (stood, size) = {turn: together([game[turn] for game in games]) for turn in games[0]}, stands_at(home.place)
    b, rest, told, few = torch.arange(len(one), device="cuda"), home.there.clone(), [], which < len(pictures) * QUESTIONS
    rest[b, one] = False
    push, undone = (stands_at(builds[0].place)[0] - stood)[b, one], {}
    pushed, along = push.norm(dim=-1) / size[b, one, 0], nn.functional.cosine_similarity(push, stood[b, one], dim=-1).abs() > .5 ** .5
    for turn, build in builds.items():
        off, there = (stands_at(build.place)[0] - stood).norm(dim=-1) / size[..., 0], build.there[b, one]
        back = torch.where(there, 1 - off[b, one] / pushed, 0.)
        undone[turn] = back.median().item()
        told.append(f"after {turn} turns {100 * undone[turn]:.0f}% of the push is undone (sideways {100 * back[~along].median():.0f}%, along the line of sight {100 * back[along].median():.0f}%), the pushed one is {off[b, one].median():.2f} of its size away, back in {100 * (there & (off[b, one] < BACK)).float().mean():.0f}%, dropped {100 * (~there).float().mean():.0f}%; the rest moved {off[rest].median():.3f}, over {STILL} {100 * (off[rest] > STILL).float().mean():.0f}%, dropped {100 * (~build.there[rest]).float().mean():.0f}%, new ones a photo {(build.there & ~home.there).sum() / len(b):.1f}")
    print(f"PUSHED step {step} {title} ({len(b)}): " + " | ".join(told), flush=True)
    return {turn: {k: v.flatten(0, 1).cpu() for k, v in zip(("raws", "sures", "place", "exists"), as_said(build[:len(pictures)]))} | dict(which=which[few].cpu(), rows=rows[few].cpu(), pictures=pictures.cpu(), one=one[:len(pictures)].cpu(), undone=undone[turn]) for turn, build in builds.items()}


# box: The score of the whole game from an empty scene, with the build after each turn count beside it
@torch.no_grad()
def read_games(teacher, shown, pictures, title, step):
    data, said = teacher.data, {}
    games = [played(teacher.player, shown, teacher.turns, nothing_yet(len(some)), *data.photo(some)) for some in pictures.split(8)]
    for turn in games[0]:
        one = iter(games)
        said[turn] = read(lambda *_: as_said(next(one)[turn]), data, pictures, f"{title} after {turn} turns", step)
    return said


def main(lessons, out, steps, at_once, taught, shown, turns, seed, *starts):
    began, out, (steps, at_once, taught, shown, turns, seed) = time.time(), Path(out), map(int, (steps, at_once, taught, shown, turns, seed))
    data = Lessons(lessons, taught)
    deep = data.place[data.picture < taught, 3]
    torch.manual_seed(seed)
    player = Player(deep.mean(), deep.std(), (data.lens / data.true_lens)[:taught].median()).cuda()
    data.flat_middles, teacher, score = player.flat.mean(1), Teacher(data, player, turns, starts), read_pushed if starts == ("pushed",) else read_games
    fast = torch.optim.AdamW(player.parameters(), lr=RATE, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, RATE, steps, pct_start=.05)
    seen, unseen = torch.linspace(0, taught - 1, min(READ_ON, taught)).round().long().cuda(), torch.arange(taught, len(data.names), device="cuda")[-READ_ON:]
    begun = time.time()
    for step in range(1, steps + 1):
        clock.on = told = step in (1, 10, 100) or step % 250 == 0
        clock.spent.clear()
        parts, looks = teacher.turn(shown, torch.randperm(POOL, device="cuda")[:at_once])
        with clock("learning"):
            fast.zero_grad()
            sum(parts.values()).backward()
            nn.utils.clip_grad_norm_(player.parameters(), 1., error_if_nonfinite=True)
            fast.step(), rate.step()
        if told:
            print(f"step {step} " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()) + f" | looks wrong {100 * looks['before']:.1f}% before the turn, {100 * looks['after']:.1f}% after | {at_once * step / (time.time() - begun):.0f} turns a second, this step in ms: " + ", ".join(f"{k} {1000 * v:.0f}" for k, v in clock.spent.items()) + f", card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step % (READ_EVERY // 4) == 0 or step == steps:
            for title, some in (("TAUGHT", seen), ("UNSEEN", unseen)):
                if len(some):
                    for turn, said in score(teacher, shown, some, title, step).items():
                        folder = out / f"{title}_{turn}_turns"
                        folder.mkdir(parents=True, exist_ok=True)
                        torch.save({title: said}, folder / f"{step}.pt")
            torch.save(dict(player=player.state_dict(), step=step, names=data.names), out / f"{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
