# The shapes said from photo 1, corrected by looking at where each lands in every photo of the walk: python -m genpoint3d.model.more_photos <folder of the walks' lessons> <folder of the same photos each read by Pi4 alone> <the one-photo save> <out folder> <steps> <walks a step> <walks taught> <unseen walks, and those with hidden shapes> <what the first look scores on the unseen> <steps read at>
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.scene import stands_at
from genpoint3d.model.shape_slots import BANDS, NOTE, waves
from genpoint3d.model.simple_shapes import FORMS, INSIDE, SIDE, WIDTH, Block, best_of, flat_rays, kind_starts, two
from genpoint3d.model.whole_picture import QUESTIONS, RATE, READ_ON, Lessons, Whole, drawn, in_the_picture, looking_at, matched, pulls, read, read_ahead, seen_from_the_camera

ROUNDS, HEADS, ALIKE, PHOTO_1_ALONE = 3, 8, 8, .25
DISTANCES = (.9, .95, .98, 1.02, 1.05, 1.1)
SIDES = torch.cat([torch.eye(3), -torch.eye(3)])
CORNERS = .7 * torch.tensor([[1., 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, -1], [-1, -1, -1]])
LOOKED_AT = 1 + len(SIDES) + len(CORNERS) + len(DISTANCES)


def smoothly(picture, at):
    return nn.functional.grid_sample(picture, 2 * (at - 1 / 768), padding_mode="border", align_corners=False)


# box: The second look, the same layers in every round: look at the shape in every photo, move it, look again from the new place
class MorePhotos(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.note = nn.Linear(head.note.in_features, WIDTH)
        self.note.load_state_dict(head.note.state_dict())
        self.register_buffer("notes_middle", head.notes_middle.clone()), self.register_buffer("notes_spread", head.notes_spread.clone())
        self.even_notes, self.even_shape = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.near, self.which_spot, self.nothing = nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.Parameter(torch.randn(LOOKED_AT, WIDTH) * .02), nn.Parameter(torch.randn(WIDTH) * .02)
        self.calm_spots, self.own_spots = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * len(CORNERS))
        self.compare, self.even = nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH // ALIKE)
        self.told, self.told_numbers = two(2 * WIDTH), two(ALIKE + 2 * (1 + 2 * BANDS) + 11)
        self.calm, self.calm_told, self.ask, self.keys, self.join, self.among = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, WIDTH), Block()
        self.calm_end, self.say = nn.LayerNorm(WIDTH), two(WIDTH, len(FORMS) * 18 + 5)
        for quiet in (self.own_spots, self.say[-1]):
            nn.init.zeros_(quiet.weight), nn.init.zeros_(quiet.bias)

    # box: Every photo's notes, each patch mixed with its neighbours, then made one size
    def seen(self, notes):
        told = self.note((notes.float() - self.notes_middle) / self.notes_spread).flatten(0, 1).transpose(1, 2).unflatten(2, (SIDE, SIDE))
        return self.even_notes((told + self.near(told)).movedim(1, -1)).movedim(-1, 1)

    # box: The spots a shape is looked at: its middle, its 6 sides, 6 it picks itself, and its middle a little nearer and farther along photo 1's line of sight
    @torch.autocast("cuda", enabled=False)
    def spots(self, x, raws, sures, place):
        (knobs, turns, at), (middle, size) = (v.unflatten(0, sures.shape[:2]) for v in best_of(raws.flatten(0, 1), sures.flatten(0, 1))), stands_at(place)
        half = (knobs[..., :3] / 2 + knobs[..., 4:5])[..., None, :]
        own = CORNERS.to(x.device) + self.own_spots(self.calm_spots(x)).float().unflatten(-1, (-1, 3))
        on_it = torch.cat([SIDES.to(x.device).expand(*x.shape[:2], -1, -1), own], 2) * half @ turns.transpose(-1, -2)
        on_it = middle[..., None, :] + size[..., None] * (at[..., None, :] + on_it)
        return torch.cat([middle[..., None, :], on_it, middle[..., None, :] * middle.new_tensor(DISTANCES)[:, None]], 2)

    # box: Each spot put into each photo through Pi4's cameras and read there smoothly between patches, beside photo 1's note of the same spot, how alike the two are, whether photo 1 has the spot in it, how far past the spot Pi4 sees in that photo and in photo 1 read alone, and where that photo's camera is
    @torch.autocast("cuda", enabled=False)
    def look(self, seen, depths, alone, cameras, wide, shown, spots, place):
        (middle, size), many = stands_at(place), cameras.shape[1]
        turned, stood = cameras[:, :, None, :3, :3], cameras[:, :, None, None, :3, 3]
        there = (spots[:, None] - stood) @ turned
        deep = there[..., 2:]
        at = there[..., :2] / deep.clamp_min(.05) / wide[:, None, None, None, None]
        inside = (deep[..., 0] > .05) & ((at - 1 / 768).abs().amax(-1) < .5)
        flat = at.flatten(0, 1).clamp(-2, 2)
        note = smoothly(seen.float(), flat).permute(0, 2, 3, 1).unflatten(0, (-1, many))
        first = note[:, :1].expand_as(note)
        compared = [self.even(self.compare(one).unflatten(-1, (ALIKE, -1))) for one in (note, first)]
        past = lambda far, by: ((far[..., None] - by) / size[:, None, :, None])
        beyond = torch.cat([past(smoothly(depths.flatten(0, 1)[:, None], flat)[:, 0].unflatten(0, (-1, many)), deep),
                            past(smoothly(alone[:, None], flat.unflatten(0, (-1, many))[:, 0])[:, :1], deep[:, :1]).expand_as(deep)], -1).clamp(-2, 2)
        towards = looking_at(place)
        turn = lambda way: way @ towards[:, None]
        camera = (stood[..., 0, :] - middle[:, None]).expand(-1, -1, middle.shape[1], -1)
        off = camera.norm(dim=-1, keepdim=True)
        camera = torch.cat([(camera[..., None, :] / off[..., None] @ towards[:, None])[..., 0, :], (off / size[:, None]).log()], -1)[..., None, :].expand(-1, -1, -1, LOOKED_AT, -1)
        where = turn((spots - middle[..., None, :])[:, None] / size[:, None, :, None]).expand(-1, many, -1, -1, -1)
        within = (at + .5) * SIDE % 1 - .5
        is_first = torch.zeros_like(deep).index_fill_(1, torch.zeros(1, dtype=torch.long, device=deep.device), 1.)
        alike = (compared[0] * compared[1]).mean(-1)
        told = torch.cat([note, first, alike, waves(beyond / 2), where.clamp(-4, 4), camera, within.clamp(-1, 1), is_first, inside[:, :1, ..., None].expand_as(deep)], -1)
        return told.transpose(1, 2), (inside & shown[:, :, None, None]).transpose(1, 2).flatten(2, 3)

    # box: At every spot the notes and the numbers go in through their own layers and are added, so neither drowns the other; each shape weighs its spots in every photo by itself, spots outside a photo left out, then the shapes hear each other
    def weighed(self, x, told, in_it):
        told = torch.cat([(self.told(told[..., :2 * WIDTH]) + self.told_numbers(told[..., 2 * WIDTH:]) + self.which_spot).flatten(2, 3), self.nothing.expand(*x.shape[:2], 1, -1)], 2)
        in_it = nn.functional.pad(in_it, (0, 1), value=True)
        asks = self.ask(self.calm(x)).unflatten(-1, (HEADS, 1, -1))
        keys, values = self.keys(self.calm_told(told)).unflatten(-1, (2, HEADS, -1)).permute(3, 0, 1, 4, 2, 5)
        looked = nn.functional.scaled_dot_product_attention(asks.to(values.dtype), keys, values, attn_mask=in_it[:, :, None, None])
        return self.among(x + self.join(looked.flatten(2)))

    # box: The shape corrected: every kind's guess, which kind, where it stands in its own size, and whether it is there
    def moved(self, x, raws, sures, place, exists):
        said = self.say(self.calm_end(x)).float()
        guesses, put, size = said[..., :-5].unflatten(-1, (len(FORMS), 18)), said[..., -5:-1], place[..., 2:3].exp()
        there = place + torch.cat([put[..., :2] * size, put[..., 2:3], put[..., 3:] * size.clamp_max(1)], -1)
        return raws + seen_from_the_camera(guesses[..., :17], place), sures + guesses[..., 17], there, exists + said[..., -1]

    # box: One look: its spots, read in every photo, weighed; worked out again on the way back, so three rounds fit on the card
    def looked(self, x, raws, sures, place, *photos):
        return self.weighed(x, *self.look(*photos, self.spots(x.float(), raws, sures, place), place))

    def forward(self, first, notes, depths, alone, cameras, shown):
        x, *said, marks, wide = first
        rounds = []
        with torch.autocast("cuda", torch.bfloat16):
            seen, x = self.seen(notes), self.even_shape(x)
            for _ in range(ROUNDS):
                raws, sures, place, _ = said = [one.detach() for one in said]
                x = checkpoint(self.looked, x, raws, sures, place, seen, depths, alone, cameras, wide[:, 0], shown, use_reentrant=False)
                said = self.moved(x, *said)
                rounds.append((*said, marks, wide))
        return rounds


# box: The first look: the one-photo network, frozen, on photo 1 read alone, its answers made once and kept, then the lens Pi4 sees in all the photos put into them
class Walks(Lessons):
    def __init__(self, folder, alone, save, taught):
        super().__init__([folder], [taught])
        self.many, own = self.many_frames[0].item(), [torch.load(Path(alone) / piece.name, weights_only=False, mmap=True) for piece in sorted(Path(folder).glob("*.pt"))]
        assert [name for one in own for name in one["names"]] == self.names and (self.many_frames == self.many).all()
        own = {k: torch.cat([one[k][:, 0] for one in own]) for k in ("points", "lens")}
        self.cameras = self.cameras.unflatten(0, (-1, self.many))
        self.depths, self.alone = (self.as_picture(points[..., 2]) for points in (self.points.unflatten(0, (-1, self.many)), own["points"].view(len(self.names), SIDE ** 2, INSIDE ** 2, 3)))
        kept = Path(folder).parent / f"first_look_{Path(save).parent.name}_{Path(save).stem}.pt"
        head = torch.load(save, weights_only=False, mmap=True)["head"]
        self.head = Whole(*(head[k] for k in ("deep_middle", "deep_spread", "lens_off")), kind_starts, sum(x.shape[-1] for x in self.notes[0]) - NOTE).cuda()
        self.head.load_state_dict(head)
        if not kept.exists():
            torch.save(dict(names=self.names, said=self.first_said(own)), kept)
        kept = torch.load(kept, weights_only=False)
        assert kept["names"] == self.names
        x, raws, sures, place, exists, marks, wide = (one.cuda() for one in kept["said"])
        lens = self.lens.unflatten(0, (-1, self.many)).log().mean(1).exp()
        told = ((lens / self.true_lens)[:taught].median() / lens)[:, None].expand_as(wide)
        by = (told / wide).log()[..., None]
        self.first = x, raws, sures, torch.cat([place[..., :2] * by.exp(), place[..., 2:3] + by, place[..., 3:]], -1), exists, marks, told

    def as_picture(self, patches):
        return patches.float().unflatten(-2, (SIDE, SIDE)).unflatten(-1, (INSIDE, INSIDE)).transpose(-3, -2).flatten(-4, -3).flatten(-2, -1).cuda()

    @torch.no_grad()
    def first_said(self, own):
        some = []
        for pictures in torch.arange(len(self.names)).split(8):
            x, (*said, marks, wide) = self.head.thought(self.notes_told(pictures)[:, 0], own["points"][pictures].cuda(), own["lens"][pictures].cuda())
            some.append([one.float().cpu() for one in (x, *said, marks[:, :, -1:], wide)])
        return [torch.cat(one) for one in zip(*some)]

    def notes_told(self, pictures, ready=None):
        order, notes = ready or self.notes_of(pictures.cpu())
        return torch.cat([torch.cat([x.cuda() for x in beside], -1) for beside in notes])[order.cuda()]

    def first_of(self, pictures):
        return [one[pictures] for one in self.first]

    def told_of(self, pictures, ready=None):
        return self.first_of(pictures), self.notes_told(pictures, ready), self.depths[pictures], self.alone[pictures], self.cameras[pictures]


def notes_of_another_walk(data, some):
    first, notes, *told = data.told_of(some)
    return first, torch.cat([notes[:, :1], data.notes_told((some + 1) % len(data.names))[:, 1:]], 1), *told


def only_first(shown, those):
    shown[those, 1:] = False
    return shown


# box: What the second look adds, walk by walk, over the first look with the lens put in
def gained(data, before, now):
    built = []
    for one in (before, now):
        rows, score = one["rows"], one["stands"] * (one["exists"][one["which"]] > 0)
        built.append(torch.stack([score[some].mean() for i in one["pictures"] if (some := data.loose[rows] & (data.picture[rows] == i)).any()]))
    more = built[1] - built[0]
    return f"a walk {more.mean():+.3f} give or take {more.std() / len(more) ** .5:.3f}, better on {(more > 0).sum()} of {len(more)}"


def main(folder, alone, save, out, steps, at_once, taught, unseen, first_scores, *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps, at_once, taught, unseen, reads = int(steps), int(at_once), int(taught), [int(x) for x in unseen.split(",")], {int(x) for x in reads}
    data = Walks(folder, alone, save, taught)
    data.flat_middles = flat_rays().mean(1)
    assert taught + sum(unseen) == len(data.names)
    torch.manual_seed(0)
    second = MorePhotos(data.head).cuda()
    print(f"{taught} walks taught, {unseen} not, {data.many} photos each | the second look has {sum(x.numel() for x in second.parameters()) / 1e6:.1f} million numbers", flush=True)
    everything = lambda many: torch.ones(many, data.many, dtype=torch.bool, device="cuda")
    span = lambda first, many: torch.arange(first, first + many, device="cuda")
    groups = {"TAUGHT": torch.linspace(0, taught - 1, min(READ_ON, taught)).round().long().cuda(), "UNSEEN": span(taught, unseen[0]), "UNSEEN WITH HIDDEN": span(taught + unseen[0], unseen[1])}
    with torch.no_grad():
        two_walks = groups["UNSEEN"][:2]
        for said in second(*data.told_of(two_walks), everything(2)):
            assert all(torch.equal(one, other) for one, other in zip(said, data.first_of(two_walks)[1:])), "the second look must add nothing before it is taught"
    print("on 2 walks the untaught second look gives exactly the first look with the lens put in", flush=True)

    def read_all(step, say, named="", titles=groups):
        torch.manual_seed(0)
        return {title: read(say, data, groups[title], title + named, step) for title in titles}

    looks = lambda some: second(*data.told_of(some), everything(len(some)))
    others = {"PHOTO 1 ONLY, WITH PI4'S 8-PHOTO DEPTH": lambda some: second(*data.told_of(some), only_first(everything(len(some)), slice(None)))[-1],
              "NOTES OF PHOTOS 2-8 FROM ANOTHER WALK": lambda some: second(*notes_of_another_walk(data, some), everything(len(some)))[-1]}
    others |= {f"AFTER ROUND {k + 1} OF {ROUNDS}": lambda some, k=k: looks(some)[k] for k in range(ROUNDS - 1)}
    before = read_all(0, lambda some: data.first_of(some)[1:])
    one = before["UNSEEN"]
    began_at = (one["stands"] * (one["exists"][one["which"]] > 0))[data.loose[one["rows"]]].mean().item()
    assert abs(began_at - float(first_scores)) < .005, f"the first look scores {began_at:.3f} on the unseen, not {first_scores}"
    fast = torch.optim.AdamW(second.parameters(), lr=RATE, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, RATE, steps, pct_start=.05)
    begun, seen_from_1 = time.time(), data.kind < 4
    for step, (pictures, notes) in zip(range(1, steps + 1), read_ahead(data, drawn([0], [taught], [at_once]))):
        fast.zero_grad()
        rows, batch = data.rows_of(pictures)
        first, *told = data.told_of(pictures, notes)
        which = matched(data, in_the_picture(first[1:], data.true_lens[pictures])[0], rows, batch)
        seen, graded = seen_from_1[rows], torch.ones(at_once * QUESTIONS, device="cuda")
        graded[which[~seen]] = 0
        rows, which = rows[seen], which[seen]
        rounds = second(first, *told, only_first(everything(at_once), torch.rand(at_once, device="cuda") < PHOTO_1_ALONE))
        parts = [pulls(data, in_the_picture(said, data.true_lens[pictures])[0], rows, which, pictures, graded) for said in rounds]
        parts = {k: sum(one[k] for one in parts) / ROUNDS for k in ("answer", "sure", "place", "exists")}
        sum(parts.values()).backward()
        nn.utils.clip_grad_norm_(second.parameters(), 1., error_if_nonfinite=True)
        fast.step(), rate.step()
        if step in (1, 10, 100) or step % 250 == 0:
            print(f"PARTS step {step}: " + " ".join(f"{k} {v.item():.3f}" for k, v in parts.items()) + f" | {(time.time() - begun) / step:.3f}s a step, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step in (10, 100):
            moved = (rounds[-1][2] - first[3])[..., 3].flatten()[which].abs().median().item()
            print(f"MOVED step {step}: the second look moves the distance by {moved:.2%}, half the shapes less", flush=True)
            assert step < 100 or moved > .001, "the second look moves nothing, as before"
        if step in reads or step == steps:
            with torch.no_grad():
                now = read_all(step, lambda some: looks(some)[-1])
                for title in groups:
                    print(f"GAINED step {step} {title}: {gained(data, before[title], now[title])}", flush=True)
                for named, say in others.items():
                    for title, other in read_all(step, say, ", " + named, ("TAUGHT", "UNSEEN")).items():
                        print(f"GAINED step {step} {title}, {named}: {gained(data, before[title], other)} | the full look less this {gained(data, other, now[title])}", flush=True)
            torch.save(dict(second=second.state_dict(), first=str(save), step=step, names=data.names, **now), out / f"{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
