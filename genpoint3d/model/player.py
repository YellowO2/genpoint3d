# The same network in a loop: it looks at the photo beside the drawing of what it has built, says a move for every shape, the engine makes the moves and draws the build again; taught from its own misses, once shown its drawing and once with the drawing blanked: python -m genpoint3d.model.player <lessons.pt, or several with commas> <the photo network's save> <out folder> <steps> <photos a step, from each lessons.pt> <photos taught, of each> <steps between reads>
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DINOv3ViTModel

from genpoint3d.inputs.dinov3_notes import WEIGHTS, dinov3_notes
from genpoint3d.model.scene import DRAWN_SIDE, MOVES, PICTURE_SIDE, Build, drawn, moved, painted, picture_rays, written
from genpoint3d.model.shape_slots import BANDS, NOTE, squashed, superfrustum, turn_from_6d, waves
from genpoint3d.model.simple_shapes import FORMS, INSIDE, SIDE, WIDTH, kind_starts, shape_of, two, ways_of
from genpoint3d.model.whole_picture import FAR, QUESTIONS, RATE, ROOM, SURFACE, TWICE, Lessons, Whole, drawn as shuffled, off_at_its_spots, off_the_surface, off_the_things, read_ahead, turned_off

READ_AT, WAVES, FARTHEST_MOVE, OWN, TURNS_TAUGHT, TURNS_READ, KNOWN_SLOWER, SMALLEST, LARGEST, SCENE, SLOWEST = (0, 2), 1 + 2 * BANDS, 2., 10., 2, 3, 5, 60, 3, 7, 3
DINOV3, LOOKED_AT = "dinov3at18_", 18
CLOSE_SIDE, WIDER, CLOSE_TOGETHER, NARROW, SQUEEZED = 14, 1.2, 128, 256, 16
SMALL_EYES = "facebook/dinov3-vits16-pretrain-lvd1689m", 9, 384
READ_RAYS = torch.arange(DRAWN_SIDE ** 2).view(SIDE, DRAWN_SIDE // SIDE, SIDE, -1)[:, READ_AT][..., READ_AT].permute(0, 2, 1, 3).flatten()
READ_POINTS = [row * INSIDE + column for row in READ_AT for column in READ_AT]


# box: The same eyes for the photo and for its own drawing: DINOv3, frozen, its notes at layer 18
class Eyes:
    def __init__(self, weights=WEIGHTS, depth=LOOKED_AT):
        self.model, self.depth = DINOv3ViTModel.from_pretrained(weights, local_files_only=True).cuda().eval(), depth
        self.model.model.layer = self.model.model.layer[:depth]

    def __call__(self, pictures, grow=PICTURE_SIDE // DRAWN_SIDE):
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([dinov3_notes(self.model, some.repeat_interleave(grow, 1).repeat_interleave(grow, 2), {DINOV3: self.depth})[DINOV3].flatten(1, 2).float() for some in pictures.split(32)])


def lens_of_each(own, lens):
    return own[:, None] * (lens[:, :1] / lens)[..., None, None]


# box: Engine draws the build from the camera of every real frame: along each patch's lines of sight, which shape is met, where, how deep and facing which way, and what the eyes say of the picture
@torch.no_grad()
def drawing_of(build, own, lens, cameras, eyes):
    ahead = ways_of(picture_rays().to(lens.device) * lens_of_each(own, lens))
    ways, stands = torch.einsum("bfij,bfrj->bfri", cameras[..., :3, :3], ahead), cameras[..., :3, 3]
    first, far, faces = drawn(build, stands, ways)
    notes = eyes(painted(first, faces, build.there).flatten(0, 1)).unflatten(0, first.shape[:2])
    first, far, faces, ways, ahead = (x[:, :, READ_RAYS] for x in (first, far, faces, ways, ahead))
    far = torch.where(first >= 0, far, 0)[..., None]
    return first, stands[:, :, None] + far * ways, far * ahead[..., 2:], faces, notes


def blank(drawing):
    first, *others = drawing
    return torch.full_like(first, -1), *map(torch.zeros_like, others)


# box: The close look: around every shape a square a bit wider than the shape, the photo and the drawing of the build cut the same, both seen by the same small eyes, DINOv3 ViT-S, frozen; a shape too large for a square smaller than the photo has none
@torch.no_grad()
def close_look(build, own, photos, eyes, shown):
    knobs, _, middles = build.shapes()
    half = WIDER / 2 * (knobs[..., :3] + 2 * knobs[..., 4:5]).norm(dim=-1) / build.place[..., 3].exp()
    batch, slot = where = (build.there & (2 * half < own[:, :, 0])).nonzero(as_tuple=True)
    looks = []
    for of, one in zip(batch.split(CLOSE_TOGETHER), slot.split(CLOSE_TOGETHER)):
        spots = lambda side: build.place[of, one, None, :2] + 2 * half[of, one, None, None] * picture_rays(side).cuda()
        dots, drawn_dots = CLOSE_SIDE * 16, CLOSE_SIDE * INSIDE
        photo = F.grid_sample(photos[of].permute(0, 3, 1, 2).float(), (2 * spots(dots) / own[of]).unflatten(1, (dots, dots)), align_corners=False).permute(0, 2, 3, 1)
        first, far, faces = drawn(build[of], torch.zeros(len(of), 1, 3, device="cuda"), ways_of(spots(drawn_dots))[:, None])
        off = ((far[:, 0] - middles[of, one].norm(dim=-1, keepdim=True)) / (half * build.place[..., 3].exp())[of, one, None]).clamp(-2, 2)
        met = torch.stack([first[:, 0] == one[:, None], first[:, 0] >= 0, torch.where(first[:, 0] >= 0, off, 0)], -1).float()
        met = met.unflatten(1, (CLOSE_SIDE, INSIDE, CLOSE_SIDE, INSIDE)).transpose(2, 3).flatten(3).flatten(1, 2)
        looks.append((eyes(photo, 1), shown * eyes(painted(first, faces, build.there[of])[:, 0]), shown * met))
    return where, *map(torch.cat, zip(*looks))


# box: Photo and drawing laid on each other patch by patch, looked over twice, and squeezed to one note for the shape
class Close(nn.Module):
    def __init__(self):
        super().__init__()
        self.photo, self.drawing, self.met = nn.Linear(SMALL_EYES[-1], NARROW), nn.Linear(SMALL_EYES[-1], NARROW), nn.Linear(3 * INSIDE ** 2, NARROW)
        self.where = nn.Parameter(.02 * torch.randn(CLOSE_SIDE ** 2, NARROW))
        self.looks = nn.Sequential(*(nn.TransformerEncoderLayer(NARROW, 8, 4 * NARROW, 0., "gelu", batch_first=True, norm_first=True) for _ in range(2)))
        self.squeeze = nn.Sequential(nn.LayerNorm(NARROW), nn.Linear(NARROW, SQUEEZED), nn.Flatten(), nn.GELU(), nn.Linear(SQUEEZED * CLOSE_SIDE ** 2, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2 * WIDTH))
        nn.init.zeros_(self.squeeze[-1].weight), nn.init.zeros_(self.squeeze[-1].bias)

    def forward(self, photo, drawing, met):
        return self.squeeze(self.looks(self.photo(photo) + self.drawing(drawing) + self.met(met) + self.where))


# box: The photo network with all it knows, in a loop: every question is told how its shape stands now; beside the photo's patches lie the drawing's, each the same patch of the photo with what the drawing shows there; the same rounds look at both; the last layer of the moves starts at zero, so an untaught turn changes nothing
class Player(Whole):
    def __init__(self, begun_from, beside, zooms=False):
        super().__init__(*torch.tensor([0., 1., 1.]), kind_starts, beside)
        self.load_state_dict(torch.load(begun_from, weights_only=False, mmap=True, map_location="cpu")["head"])
        self.known = list(self.parameters())
        self.now, self.hear, self.frame = nn.Sequential(two(17 + 4 * WAVES), nn.LayerNorm(WIDTH)), nn.Linear(WIDTH, WIDTH), nn.Linear(12, WIDTH, bias=False)
        self.at, self.eyes_say, self.whose = two(len(READ_POINTS) * (3 * WAVES + 5)), nn.Linear(beside, WIDTH), nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.calm, self.move = nn.LayerNorm(WIDTH), two(2 * WIDTH, sum(MOVES.values()))
        nn.init.normal_(self.hear.weight, std=1e-3), nn.init.zeros_(self.hear.bias)
        nn.init.zeros_(self.move[-1].weight), nn.init.zeros_(self.move[-1].bias)
        with torch.no_grad():
            self.eyes_say.weight.copy_(self.note.weight[:, NOTE:])
        if zooms:
            self.close = Close()

    def forward(self, photo, own, build, drawing, close=None):
        notes, points, lens, cameras = photo
        first, spots, deep, faces, drawn_notes = drawing
        turns, stands = cameras[..., :3, :3], cameras[..., :3, 3]
        in_first = torch.einsum("bfij,bfpsj->bfpsi", turns, points) + stands[:, :, None, None]
        from_first = torch.cat([(turns - torch.eye(3, device=lens.device)).flatten(-2), stands / self.deep_middle.exp()], -1)
        put = torch.cat([build.place[..., :2] / own, build.place[..., 2:3] - own.log(), (build.place[..., 3:] - self.deep_middle) / self.deep_spread], -1).clamp(-4, 4)
        met, rough = deep > 0, points[..., READ_POINTS, 2:].flatten(2, 3)
        apart = torch.where(met, (deep.clamp_min(.05) / rough.clamp_min(.05)).log().clamp(-2, 2), 0)
        rays = torch.cat([waves(self.written(spots)) * met, met, apart, faces], -1).unflatten(2, (SIDE ** 2, -1)).flatten(-2)
        shows = first[..., None] == torch.arange(QUESTIONS, device=lens.device)
        shows = shows.unflatten(2, (SIDE ** 2, -1))
        with torch.autocast("cuda", torch.bfloat16):
            told = self.patches(notes.flatten(0, 1), in_first.flatten(0, 1), lens.flatten(), turns.flatten(0, 1))[1].unflatten(0, lens.shape) + self.frame(from_first)[:, :, None]
            now = self.now(torch.cat([build.raw[..., :8], turn_from_6d(build.raw[..., 8:14]).flatten(-2), waves(put)], -1))
            x = self.questions + self.hear(now) * build.there[..., None]
            if close is not None:
                where, *looks = close
                asked, told_close = torch.zeros(*build.there.shape, 2 * WIDTH, device=lens.device).index_put(where, self.close(*looks).float()).chunk(2, -1)
                x, now = x + asked, now + told_close
            whose = torch.einsum("bfpq,bqw->bfpw", shows.float().mean(3), self.whose(x))
            seen = torch.cat([told, told + self.at(rays) + self.eyes_say(drawn_notes) + whose], 1).flatten(1, 2)
            of_patches, its_own = self.marks[1](told.flatten(1, 2)).transpose(1, 2) / WIDTH ** .5, torch.where(shows.any(3).flatten(1, 2).transpose(1, 2), OWN, -OWN)
            for look in self.blocks:
                marks = self.marked(x, of_patches)[:, :, 0]
                x = look(x, seen, torch.cat([marks, torch.maximum(marks, its_own)], -1))
            amounts = self.move(torch.cat([self.calm(x), now], -1))
        return Build(*moved(build, FARTHEST_MOVE * squashed(amounts.float() / FARTHEST_MOVE)), build.there, build.kind)


def in_the_world(build, own, true_lens):
    off = (own * true_lens[:, None, None]).log()
    return Build(build.raw, torch.cat([build.place[..., :2] / off.exp(), build.place[..., 2:3] - off, build.place[..., 3:]], -1), build.there, build.kind)


# box: The lesson of a move: the one surface all the shapes make together against the true skins, and the floor against the true floor
def lesson(data, build, pictures):
    shapes, (rows, batch) = build.shapes(), data.rows_of(pictures)
    share = data.huge[rows].float().mean()
    rows, batch = rows[data.huge[rows]], batch[data.huge[rows]]
    off = off_at_its_spots([x[batch] for x in shape_of(nn.functional.pad(build.raw, (0, 3)))], build.place[batch], data, rows)
    floor = torch.where(build.there[batch], off, torch.inf).argmin(1)
    others = build.there.index_put((batch, floor), torch.tensor(False, device="cuda"))
    missed, twice = zip(*(off_the_surface(data.things, picture, [x[i][others[i]] for x in shapes])[:2] for i, picture in enumerate(pictures.tolist())))
    return SURFACE * torch.stack(missed).mean() + TWICE * torch.stack(twice).mean() + FAR * share * off.gather(1, floor[:, None]).mean()


# box: The score of every thing: how much of its skin the joined shapes come within a tenth and a twentieth of its size of, and how much of its room and theirs is shared
@torch.no_grad()
def close(data, build, pictures):
    told, things = [], data.things
    for knobs, turns, middles, there, picture in zip(*build.shapes(), build.there, pictures.tolist()):
        own = (things["picture"] == picture).nonzero()[:, 0]
        for j in own[things["pixels"][own] > SMALLEST]:
            ours = there & (longest(knobs) < LARGEST * things["sizes"][own].max())
            around = (torch.rand(8000, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0)) - .5) * 2 * ROOM
            spots = torch.cat([things["skins"][things["asset"][j]], around]) @ things["turns"][j].T * things["sizes"][j] + things["stands"][j]
            away = superfrustum(torch.einsum("nsi,nij->nsj", spots - middles[ours, None], turns[ours]), knobs[ours, None]) / things["sizes"][j]
            away = nn.functional.pad(away, (0, 0, 0, 1), value=9.)
            skin, inside, true = away[:, :-8000].abs().amin(0), away[:, -8000:].amin(0) < 0, off_the_things(things, own, spots[None, -8000:]).amin(0) < 0
            told.append((picture, (skin < .1).float().mean().item(), (skin < .05).float().mean().item(), ((inside & true).sum() / (inside | true).sum()).item()))
    return torch.tensor(told)


def longest(knobs):
    return knobs[..., :3].amax(-1) + 2 * knobs[..., 4]


# box: How far apart every true shape and the one that stood nearest to it at the start are now: sideways, in distance, in size and turned, and how long and how thin that one is
@torch.no_grad()
def apart(data, start, build, pictures):
    rows, batch = data.rows_of(pictures)
    kept = data.loose[rows] & (data.kind[rows] < 3)
    rows, batch = rows[kept], batch[kept]
    true, size = data.middle[rows], longest(data.knobs[rows]) * data.half[rows]
    stood, _, at = start.shapes()
    far = (at[batch] - true[:, None]).norm(dim=-1) / size[:, None] + (longest(stood[batch]) / size[:, None]).log().abs()
    which = torch.where(start.there[batch], far, torch.inf).argmin(1)
    knobs, _, at = (x[batch, which] for x in build.shapes())
    ahead = nn.functional.normalize(true, dim=-1)
    along = ((at - true) * ahead).sum(-1, keepdim=True)
    turned = torch.where(data.form[rows] == FORMS.index("ball"), torch.nan, turned_off(data, build.raw[batch, which], rows))
    thin = (knobs[:, :3].amin(-1) + 2 * knobs[:, 4]) / longest(knobs)
    return torch.stack([pictures[batch].float(), (at - true - along * ahead).norm(dim=-1) / size, along[:, 0].abs() / size, (longest(knobs) / size).log().abs(), turned, longest(knobs) / size, thin], -1).cpu()


def by_scene(names, ours, other):
    scenes = [names[int(i)][:SCENE] for i in ours[:, 0]]
    gaps = torch.stack([(ours - other)[torch.tensor([x == one for x in scenes]), 1:].mean(0) for one in dict.fromkeys(scenes)])
    return gaps.mean(0).tolist(), (gaps.std(0) / len(gaps) ** .5).tolist()


# box: When to stop, from the unseen photos after the last turn: the drawing helped at two reads in a row, or something broke, or both arms gain alike
def over(step, reads):
    now, begun = reads[-1], reads[0]
    if len(reads) > 1 and all(x["gap"] >= .05 and x["gap_room"] > 2 * x["spread_room"] and x["shown"] >= x["first_turn"] and x["shown"] >= begun["shown"] + .05 and x["room"] >= begun["room"] for x in reads[-2:]):
        return "YES: the drawing helps"
    if step >= 100 and now["shown"] < begun["shown"] - .05:
        return "BROKEN: the shown arm is under its start"
    if now["thin"] < .8 * begun["thin"] and now["room"] < begun["room"]:
        return "THIN: the shapes go flat and share less room"
    if len(reads) > 2 and reads[-3]["shown"] > reads[-2]["shown"] > now["shown"] + .005:
        return "FALLING on unseen photos"
    if step >= 600 and now["gap"] < .02:
        return "NO: both gain alike"
    if step >= 300 and now["gap"] < .05 and now["gap"] - reads[-3]["gap"] < .01 and now["shown"] - reads[-3]["shown"] < .02:
        return "NO: flat"


def saved(x):
    return x.half().cpu() if x.is_floating_point() else x.char().cpu()


def shown_again(kept, pictures):
    return [x[pictures.cpu()].cuda().float() if x.is_floating_point() else x[pictures.cpu()].cuda().long() for x in kept]


def frames_of(data, pictures, read=None):
    told, points, lens = data.photo(pictures, read)
    return told[:, None], points[:, None], lens[:, None], data.cameras[data.first_frame[pictures]][:, None]


# box: The photo network blocks out every photo once, and the engine draws each
@torch.no_grad()
def blocked_out(player, data, eyes):
    builds, drawings = [], []
    for pictures in torch.arange(len(data.names), device="cuda").split(20):
        raws, sures, place, exists, _, wide = Whole.forward(player, *data.photo(pictures))
        raw = raws.gather(2, sures.argmax(-1)[..., None, None].expand(-1, -1, 1, 17))[:, :, 0]
        build, own = Build(*written(raw, place), exists > 0, sures.argmax(-1)), wide[:, :1, None]
        builds.append((build.raw, build.place, build.there, build.kind, own))
        *_, lens, cameras = frames_of(data, pictures)
        drawings.append([saved(x) for x in drawing_of(build, own, lens, cameras, eyes)])
    *build, own = map(torch.cat, zip(*builds))
    return Build(*build), own, [torch.cat(x) for x in zip(*drawings)]


def main(lessons, begun_from, out, steps, at_once, taught, read_every):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths, by_set, taught, steps, read_every = lessons.split(","), [int(x) for x in at_once.split(",")], [int(x) for x in taught.split(",")], int(steps), int(read_every)
    data, eyes = Lessons(paths, taught), Eyes()
    torch.manual_seed(0)
    player = Player(begun_from, sum(x.shape[-1] for x in data.notes[0]) - NOTE).cuda()
    start, own, drawings = blocked_out(player, data, eyes)
    torch.save(dict(names=data.names, own=own.cpu(), **{k: v.cpu() for k, v in vars(start).items()}), out / "block_outs.pt")
    arms, pulls, rates = {}, {}, {}
    for arm in ("shown", "blanked"):
        torch.manual_seed(0)
        arms[arm] = Player(begun_from, player.eyes_say.in_features).cuda()
        known = {id(x) for x in arms[arm].known}
        groups = [dict(params=arms[arm].known, lr=RATE / KNOWN_SLOWER), dict(params=[x for x in arms[arm].parameters() if id(x) not in known], lr=RATE)]
        pulls[arm] = torch.optim.AdamW(groups, weight_decay=.05)
        rates[arm] = torch.optim.lr_scheduler.OneCycleLR(pulls[arm], [group["lr"] for group in groups], steps, pct_start=.05)

    def game(arm, pictures, turns, read=None):
        photo, lens, build = frames_of(data, pictures, read), own[pictures], start[pictures]
        for turn in range(turns):
            if turn and arm == "shown":
                drawing = drawing_of(build, lens, *photo[2:], eyes)
            elif not turn:
                drawing = shown_again(drawings, pictures)
                drawing = drawing if arm == "shown" else blank(drawing)
            build = arms[arm](photo, lens, build, drawing)
            yield in_the_world(build, lens, data.true_lens[data.first_frame[pictures]])
            build = Build(build.raw.detach(), build.place.detach(), build.there, build.kind)

    @torch.no_grad()
    def read_all(step):
        begun, kept = time.time(), {}
        for path, many, first, end in zip(paths, taught, data.set_photo, data.set_photo[1:]):
            for title, some in (("TAUGHT", first + torch.linspace(0, many - 1, min(many, 100)).long()), ("UNSEEN", first + many + torch.linspace(0, end - first - many - 1, min(end - first - many, 200)).long())):
                if not len(some) or title == "TAUGHT" and step % (3 * read_every) and step != steps:
                    continue
                some = some.cuda()
                builds = {"start": in_the_world(start[some], own[some], data.true_lens[data.first_frame[some]])}
                for arm in arms:
                    turns = zip(*(game(arm, few, TURNS_READ) for few in some.split(20)))
                    builds |= {f"{arm} {j + 1}": Build(*(torch.cat(x) for x in zip(*(vars(one).values() for one in turn)))) for j, turn in enumerate(turns)}
                scores, misses = {name: close(data, build, some) for name, build in builds.items()}, {name: apart(data, builds["start"], build, some) for name, build in builds.items()}
                middle = {name: x[:, 1:].nanmedian(0).values for name, x in misses.items()}
                gaps = [by_scene(data.names, scores[f"shown {j + 1}"], scores[f"blanked {j + 1}"]) for j in range(TURNS_READ)]
                print(f"READ step {step} {title} {Path(path).name}: within 10%, 5%, room shared | sideways, distance, size, degrees apart | longest side to the true one, thinnest to longest")
                for name in builds:
                    print(f"  {name:10}" + " | ".join(" ".join(f"{x:.3f}" for x in part) for part in (scores[name][:, 1:].mean(0).tolist(), *middle[name].split((4, 2)))))
                print("  shown over blanked by scene: " + " | ".join(f"turn {j + 1} " + ", ".join(f"{gap:+.3f} give or take {spread:.3f}" for gap, spread in zip(*x)) for j, x in enumerate(gaps)), flush=True)
                kept[title, path] = dict(names=[data.names[i] for i in some.tolist()], pictures=some.cpu(), scores=scores, misses=misses, builds={name: {k: v.cpu() for k, v in vars(build).items()} for name, build in builds.items()})
                if title == "UNSEEN":
                    last = {arm: f"{arm} {TURNS_READ}" for arm in arms}
                    reads.append(dict(gap=gaps[-1][0][1], gap_room=gaps[-1][0][2], spread_room=gaps[-1][1][2], first_turn=scores["shown 1"][:, 2].mean().item(), thin=middle[last["shown"]][-1].item(), room=scores[last["shown"]][:, 3].mean().item()) | {arm: scores[x][:, 2].mean().item() for arm, x in last.items()})
        torch.save(kept, out / f"read_{step}.pt")
        print(f"  the read took {time.time() - begun:.0f}s", flush=True)

    reads = []
    read_all(0)
    told, begun = defaultdict(float), time.time()
    for step, (pictures, notes) in zip(range(1, steps + 1), read_ahead(data, shuffled(data.set_photo, taught, by_set))):
        with torch.no_grad():
            told["start"] += lesson(data, in_the_world(start[pictures], own[pictures], data.true_lens[data.first_frame[pictures]]), pictures).item()
        for arm in arms:
            pulls[arm].zero_grad()
            for turn, build in enumerate(game(arm, pictures, TURNS_TAUGHT, notes)):
                off = lesson(data, build, pictures)
                off.backward()
                told[f"{arm} turn {turn + 1}"] += off.item()
            nn.utils.clip_grad_norm_(arms[arm].parameters(), 1., error_if_nonfinite=True)
            pulls[arm].step(), rates[arm].step()
        if step % min(20, read_every) == 0:
            print(f"step {step}, {(time.time() - begun) / step:.2f}s a step, card {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, lesson of photos {'not yet' if step * sum(by_set) <= sum(taught) else 'already'} seen: " + ", ".join(f"{k} {v / min(20, read_every):.3f}" for k, v in told.items()), flush=True)
            told.clear()
            if (time.time() - begun) / step > SLOWEST:
                raise SystemExit("too slow")
        if step % read_every == 0 or step == steps:
            paused = time.time()
            read_all(step)
            torch.save({arm: one.state_dict() for arm, one in arms.items()} | dict(step=step), out / "last.pt")
            begun += time.time() - paused
            if step >= 100 and reads[-1]["blanked"] < reads[0]["blanked"] - .05:
                print("  the blanked arm is under its start: part of the gap is its fall, not the drawing's help", flush=True)
            if why := over(step, reads):
                print(f"STOPPED at step {step}. {why}", flush=True)
                return


if __name__ == "__main__":
    main(*sys.argv[1:])
