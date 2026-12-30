# The shapes said from photo 1, moved by checking them against how far Pi4 sees in every photo of the walk: python -m genpoint3d.model.more_photos <folder of the walks' lessons> <folder of the same photos each read by Pi4 alone> <the one-photo save> <out folder> <steps> <walks a step> <walks taught> <unseen walks, and those with hidden shapes> <what the first look scores on the unseen> <steps read at>
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from genpoint3d.model.scene import stands_at
from genpoint3d.model.shape_slots import BANDS, NOTE, waves
from genpoint3d.model.simple_shapes import INSIDE, SIDE, WIDTH, best_of, flat_rays, kind_starts, two
from genpoint3d.model.whole_picture import PLACED, RATE, READ_ON, Lessons, Whole, bearing, drawn, in_the_picture, looking_at, matched, misses, read

HEADS = 8
DISTANCES = (.9, .95, .98, 1.02, 1.05, 1.1)
SIDES = torch.cat([torch.eye(3), -torch.eye(3)])
CORNERS = .7 * torch.tensor([[1., 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, -1], [-1, -1, -1]])
LOOKED_AT = 1 + len(SIDES) + len(CORNERS) + len(DISTANCES)


# box: The second look: each shape is checked at 19 spots in every photo against how far Pi4 sees there, and moved
class MorePhotos(nn.Module):
    def __init__(self):
        super().__init__()
        self.told, self.which_spot = two(2 * (1 + 2 * BANDS) + 10), nn.Parameter(torch.randn(LOOKED_AT, WIDTH) * .02)
        self.even_shape, self.even_told, self.even_end = (nn.LayerNorm(WIDTH) for _ in range(3))
        self.ask, self.keys, self.join, self.say = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, WIDTH), two(WIDTH, 4)
        nn.init.zeros_(self.say[-1].weight), nn.init.zeros_(self.say[-1].bias)

    # box: The spots a shape is looked at: its middle, its 6 sides, 6 of its corners, and its middle a little nearer and farther along photo 1's line of sight
    def spots(self, raws, sures, place):
        (knobs, turns, at), (middle, size) = (v.unflatten(0, sures.shape[:2]) for v in best_of(raws.flatten(0, 1), sures.flatten(0, 1))), stands_at(place)
        half = (knobs[..., :3] / 2 + knobs[..., 4:5])[..., None, :]
        on_it = middle[..., None, :] + size[..., None] * (at[..., None, :] + torch.cat([SIDES, CORNERS]).to(place.device) * half @ turns.transpose(-1, -2))
        return torch.cat([middle[..., None, :], on_it, middle[..., None, :] * middle.new_tensor(DISTANCES)[:, None]], 2)

    # box: Each spot put into each photo through Pi4's cameras: how far past the spot Pi4 sees there and in photo 1 read alone, where on the shape the spot is, the way the shape is seen from that photo, where in its patch the spot falls, whether this is photo 1 and whether photo 1 has the spot in it
    def look(self, depths, alone, cameras, wide, spots, place):
        (middle, size), many = stands_at(place), cameras.shape[1]
        turned, stood = cameras[:, :, None, :3, :3], cameras[:, :, None, None, :3, 3]
        there = (spots[:, None] - stood) @ turned
        deep = there[..., 2:]
        at = there[..., :2] / deep.clamp_min(.05) / wide[:, None, None, None, None]
        inside = (deep[..., 0] > .05) & ((at - 1 / 768).abs().amax(-1) < .5)
        far = lambda depth, at: nn.functional.grid_sample(depth[:, None], 2 * (at - 1 / 768).clamp(-2, 2), padding_mode="border", align_corners=False)[:, 0]
        past = lambda far, deep: (far[..., None] - deep) / size[:, None, :, None]
        beyond = torch.cat([past(far(depths.flatten(0, 1), at.flatten(0, 1)).unflatten(0, (-1, many)), deep), past(far(alone, at[:, 0])[:, None], deep[:, :1]).expand_as(deep)], -1).clamp(-2, 2)
        towards = looking_at(place)[:, None]
        where = ((spots - middle[..., None, :])[:, None] / size[:, None, :, None] @ towards).clamp(-4, 4).expand(-1, many, -1, -1, -1)
        seen_from = (nn.functional.normalize(stood - middle[:, None, :, None], dim=-1) @ towards).expand_as(where)
        within = ((at + .5) * SIDE % 1 - .5).clamp(-1, 1)
        is_first = torch.zeros_like(deep).index_fill_(1, torch.zeros(1, dtype=torch.long, device=deep.device), 1.)
        told = torch.cat([waves(beyond / 2), where, seen_from, within, is_first, inside[:, :1, ..., None].expand_as(deep)], -1)
        return told.transpose(1, 2), inside.transpose(1, 2).flatten(2)

    # box: Each shape weighs its spots in every photo by itself, spots outside a photo left out, its middle in photo 1 always kept
    def weighed(self, x, told, inside):
        kept = inside.index_fill(-1, torch.zeros(1, dtype=torch.long, device=x.device), True)
        keys, values = self.keys(self.even_told((self.told(told) + self.which_spot).flatten(2, 3))).unflatten(-1, (2, HEADS, -1)).permute(3, 0, 1, 4, 2, 5)
        return x + self.join(nn.functional.scaled_dot_product_attention(self.ask(x).unflatten(-1, (HEADS, 1, -1)), keys, values, attn_mask=kept[:, :, None, None]).flatten(2))

    # box: The shape moved: sideways in its own size, its size, and its distance in its own size
    def moved(self, x, place):
        put, size = self.say(self.even_end(x)), place[..., 2:3].exp()
        return place + torch.cat([put[..., :2] * size, put[..., 2:3], put[..., 3:] * size.clamp_max(1)], -1)

    def forward(self, first, depths, alone, cameras):
        x, raws, sures, place, *rest, wide = first
        x = self.weighed(self.even_shape(x), *self.look(depths, alone, cameras, wide[:, 0], self.spots(raws, sures, place), place))
        return raws, sures, self.moved(x, place), *rest, wide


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
        if not kept.exists():
            torch.save(dict(names=self.names, said=self.first_said(save, own)), kept)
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
    def first_said(self, save, own):
        kept, some = torch.load(save, weights_only=False, mmap=True)["head"], []
        head = Whole(*(kept[k] for k in ("deep_middle", "deep_spread", "lens_off")), kind_starts, sum(x.shape[-1] for x in self.notes[0]) - NOTE).cuda()
        head.load_state_dict(kept)
        for pictures in torch.arange(len(self.names)).split(8):
            order, notes = self.notes_of(pictures)
            notes = torch.cat([torch.cat([x[:, 0].cuda() for x in beside], -1) for beside in notes])[order.cuda()]
            x, (*said, marks, wide) = head.thought(notes, own["points"][pictures].cuda(), own["lens"][pictures].cuda())
            some.append([one.float().cpu() for one in (x, *said, marks[:, :, -1:], wide)])
        return [torch.cat(one) for one in zip(*some)]

    def told_of(self, pictures):
        return [one[pictures] for one in self.first], self.depths[pictures], self.alone[pictures], self.cameras[pictures]


# box: What the second look adds, walk by walk, over the first look with the lens put in
def each_walk(data, one):
    rows, score = one["rows"], one["stands"] * (one["exists"][one["which"]] > 0)
    return torch.stack([score[some].mean() for i in one["pictures"] if (some := data.loose[rows] & (data.picture[rows] == i)).any()])


def gained(before, now):
    more = now["each_walk"] - before["each_walk"]
    return f"a walk {more.mean():+.3f} give or take {more.std() / len(more) ** .5:.3f}, better on {(more > 0).sum()} of {len(more)}"


def main(folder, alone, save, out, steps, at_once, taught, unseen, first_scores, *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps, at_once, taught, unseen, reads = int(steps), int(at_once), int(taught), [int(x) for x in unseen.split(",")], {int(x) for x in reads}
    data = Walks(folder, alone, save, taught)
    data.flat_middles = flat_rays().mean(1)
    assert taught + sum(unseen) == len(data.names)
    torch.manual_seed(0)
    second = MorePhotos().cuda()
    print(f"{taught} walks taught, {unseen} not, {data.many} photos each | the second look has {sum(x.numel() for x in second.parameters()) / 1e6:.1f} million numbers", flush=True)
    span = lambda first, many: torch.arange(first, first + many, device="cuda")
    groups = {"TAUGHT": torch.linspace(0, taught - 1, min(READ_ON, taught)).round().long().cuda(), "UNSEEN": span(taught, unseen[0]), "UNSEEN WITH HIDDEN": span(taught + unseen[0], unseen[1])}

    def first_look(some):
        return data.told_of(some)[0][1:]

    def second_look(some):
        return second(*data.told_of(some))

    def photo_1_only(some):
        first, depths, alone, cameras = data.told_of(some)
        return second(first, depths[:, :1], alone, cameras[:, :1])

    def read_all(step, say, named=""):
        torch.manual_seed(0)
        said = {title: read(say, data, some, title + named, step) for title, some in groups.items()}
        return {title: one | dict(each_walk=each_walk(data, one)) for title, one in said.items()}

    with torch.no_grad():
        assert all(torch.equal(*both) for both in zip(second_look(groups["UNSEEN"][:2]), first_look(groups["UNSEEN"][:2]))), "the second look must add nothing before it is taught"
    before = read_all(0, first_look)
    one = before["UNSEEN"]
    began_at = (one["stands"] * (one["exists"][one["which"]] > 0))[data.loose[one["rows"]]].mean().item()
    assert abs(began_at - float(first_scores)) < .005, f"the first look scores {began_at:.3f} on the unseen, not {first_scores}"
    fast = torch.optim.AdamW(second.parameters(), lr=RATE, weight_decay=.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(fast, RATE, steps, pct_start=.05)
    begun, seen_from_1 = time.time(), data.kind < 4
    for step, pictures in zip(range(1, steps + 1), drawn([0], [taught], [at_once])):
        fast.zero_grad()
        pictures = pictures.cuda()
        rows, batch = data.rows_of(pictures)
        which = matched(data, in_the_picture(first_look(pictures), data.true_lens[pictures])[0], rows, batch)
        rows, which = rows[seen_from_1[rows]], which[seen_from_1[rows]]
        place = in_the_picture(second_look(pictures), data.true_lens[pictures])[0][2].flatten(0, 1)[which]
        pull = PLACED * bearing(misses(data, place, rows)).mean()
        pull.backward()
        nn.utils.clip_grad_norm_(second.parameters(), 1., error_if_nonfinite=True)
        fast.step(), rate.step()
        if step in (1, 10) or step % 50 == 0:
            print(f"step {step}: place {pull.item():.3f} | {(time.time() - begun) / step:.3f}s a step, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if step in reads or step == steps:
            with torch.no_grad():
                now, near = read_all(step, second_look), read_all(step, photo_1_only, ", PHOTO 1 ONLY, WITH PI4'S 8-PHOTO DEPTH")
            for title in groups:
                print(f"GAINED step {step} {title}: {gained(before[title], now[title])} | photo 1 only {gained(before[title], near[title])} | all photos less photo 1 only {gained(near[title], now[title])}", flush=True)
            torch.save(dict(second=second.state_dict(), first=str(save), step=step, names=data.names, **now), out / f"{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
