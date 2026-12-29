# Does the close look mend the photo network's own answers: python scripts/zoom_test.py <folder of lessons> <photos taught, the rest unseen> <the photo network's save> <photo folder> <out folder> <steps> <drawn, blank: the drawing of the build blanked, or true: the true scene drawn by the engine in place of the photo> <share of the lesson from the photo network's own answers, the rest true shapes knocked>
import sys, time
from pathlib import Path

import cv2
import torch

from genpoint3d.model.player import QUESTIONS, Build, Lessons, Truth, Whole, added, moved, nothing_yet, paired
from genpoint3d.model.scene import MOVES, stands_at
from genpoint3d.model.shape_slots import turn_from_6d
from genpoint3d.model.simple_shapes import FORMS, kind_starts, ways_of
from genpoint3d.model.whole_picture import looking_at
from genpoint3d.model.zoom import AROUND, DOTS, PHOTO, Close, Zoom, grid, layer

started = time.time()
lessons, save, folder, out = (Path(sys.argv[i]).expanduser() for i in (1, 3, 4, 5)); TAUGHT, steps, arm, REAL = int(sys.argv[2]), int(sys.argv[6]), sys.argv[7], float(sys.argv[8])
assert arm in ("drawn", "blank", "true")
AT_ONCE, HIGHEST, USES, POOL, TURN_PULL, READ, READ_AT = 16, 3e-4, 5, 20, 12., 64, (500, 1000, 2000, 3000, 4000)
out.mkdir(parents=True, exist_ok=True)
data = Lessons([lessons], [TAUGHT])
MANY = len(data.names)
photos = torch.stack([torch.from_numpy(cv2.imread(str(folder / f"{name}.png"))[..., ::-1].copy()) for name in data.names]).cuda()
loose, taught, unseen = ~data.huge, torch.arange(READ, device="cuda"), torch.arange(TAUGHT, TAUGHT + READ, device="cuda")


@torch.no_grad()
def answered():
    kept = torch.load(save, weights_only=False, mmap=True, map_location="cpu")["head"]
    head = Whole(*torch.tensor([0., 1., 1.]), kind_starts, data.notes[0][1].shape[-1]).cuda()
    head.load_state_dict(kept)
    told = [head(*data.photo(some)) for some in torch.arange(MANY, device="cuda").split(AT_ONCE)]
    raws, sures, place, exists, _, wide = (torch.cat([one[i].float() for one in told]) for i in range(6))
    kind = sures.argmax(-1)
    return held(Build(*added((raws, sures, place, exists), kind), exists > 0, kind)), wide[:, :1, None]


def held(build):
    build.raw[..., 3:8] = build.raw[..., 3:8].clamp(-1, 1)
    return build


@torch.no_grad()
def stands_for(pictures):
    rows, batch = data.rows_of(pictures)
    every, there = rows[:, None].expand(-1, QUESTIONS), answers.there[pictures][batch]
    raw, place = answers.raw[pictures][batch], answers.place[pictures][batch]
    slot = paired(truth.off(raw, place, truth.nearest(raw, every), every) + 1000. * ~there, batch) % QUESTIONS
    r = torch.arange(len(rows), device="cuda")
    off = place[r, slot] - truth.place[rows]
    found = there[r, slot] & (off[:, :2].norm(dim=-1) < 1.5 * truth.place[rows, 2].exp()) & (off[:, 2].abs() < torch.tensor(3.).log())
    return rows, torch.where(found, slot, -1)


def lean(raw, want):
    between = turn_from_6d(raw[:, 8:14]).mT @ turn_from_6d(want[:, 8:14])
    angle = ((between.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos()
    axis = torch.stack([between[:, 2, 1] - between[:, 1, 2], between[:, 0, 2] - between[:, 2, 0], between[:, 1, 0] - between[:, 0, 1]], -1)
    return axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6) * angle[:, None]


def right_moves(raw, place, rows):
    want, off = truth.nearest(raw, rows), truth.place[rows] - place
    return torch.cat([off[:, [0, 1, 3]] / place[:, 2:3].exp(), lean(raw, want), want[:, :3] - raw[:, :3] + off[:, 2:3], want[:, 3:8] - raw[:, 3:8]], -1)


answers, own = answered()
truth, sort_of, answer_of = Truth(data, own), data.form + len(FORMS) * data.huge, torch.full((len(data.form),), -1, device="cuda")
for some in torch.arange(MANY, device="cuda").split(AT_ONCE):
    rows, slot = stands_for(some)
    answer_of[rows] = slot
missing = (answer_of < 0) & loose
of = ((answer_of >= 0) & (data.picture < TAUGHT)).nonzero()[:, 0]
real_misses, real_sort = right_moves(answers.raw[data.picture[of], answer_of[of]], answers.place[data.picture[of], answer_of[of]], of), sort_of[of]


def nudged(rows, batch, slot, many):
    alike = (real_sort == sort_of[rows][:, None]).float().multinomial(1)[:, 0]
    signs = (2. * torch.randint(2, (len(rows), len(MOVES)), device="cuda") - 1).repeat_interleave(torch.tensor(list(MOVES.values()), device="cuda"), 1)
    build = nothing_yet(many)
    true = truth.build(rows)
    true.raw = truth.raw[rows, torch.randint(truth.raw.shape[1], (len(rows),), device="cuda")]
    build.raw[batch, slot], build.place[batch, slot] = moved(true, real_misses[alike] * signs * 2 * torch.rand(len(rows), 1, device="cuda"))
    build.there[batch, slot], build.kind[batch, slot] = true.there, true.kind
    return held(build)


@torch.no_grad()
def begun(pictures, share_answers):
    rows, batch = data.rows_of(pictures)
    slot, real = torch.arange(len(rows), device="cuda") - torch.searchsorted(batch, batch), torch.rand(len(pictures), device="cuda") < share_answers
    build = nudged(rows, batch, slot, len(pictures))
    build = Build(*(torch.where(real.view(-1, *(1,) * (one.dim() - 1)), theirs[pictures], one) for one, theirs in zip(vars(build).values(), vars(answers).values())))
    slot = torch.where(real[batch], answer_of[rows], slot)
    mine = loose[rows] & (slot >= 0)
    return build, rows[mine], batch[mine], slot[mine]


def look(build, batch, slot, pictures):
    close = Close.of(build, batch, slot, own[pictures], photos[pictures])
    if arm == "true":
        close.dots[:, :PHOTO] = true_drawn(close.place, batch, pictures)
    return close


@torch.no_grad()
def true_drawn(place, batch, pictures):
    rows, of = data.rows_of(pictures)
    whole, slot, true = nothing_yet(len(pictures)), torch.arange(len(rows), device="cuda") - torch.searchsorted(of, of), truth.build(rows)
    for name, one in vars(whole).items():
        one[of, slot] = getattr(true, name)
    ways = ways_of(place[:, None, None, :2] + AROUND / 2 * place[:, None, None, 2:3].exp() * grid(DOTS)).flatten(1, 2)[:, None]
    return layer(Build(*(one[batch] for one in vars(whole).values())), ways, looking_at(place), *stands_at(place))[:, -PHOTO:]


def mended(close):
    dots = close.dots if arm != "blank" else torch.cat([close.dots[:, :PHOTO], torch.zeros_like(close.dots[:, PHOTO:])], 1)
    return moved(Build(close.raw, close.place, None, None), zoom(Close(close.raw, close.place, dots, close.told)))


SORTS = ("the miss without the push", "sideways %", "size %", "turn deg", "stretch %", "rounded", "taper", "push %")


def sorts(raw, place, rows):
    want, off = truth.nearest(raw, rows), place - truth.place[rows]
    sides, press = raw[:, :3] - want[:, :3], (raw[:, 3:8] - want[:, 3:8]).abs()
    no_push = torch.cat([place[:, :3], truth.place[rows, 3:]], -1)
    return torch.stack([truth.off(raw, no_push, want, rows), 100 * off[:, :2].norm(dim=-1) / truth.place[rows, 2].exp(), 100 * (off[:, 2] + sides.mean(-1)).abs(), lean(raw, want).norm(dim=-1).rad2deg(),
                        100 * (sides - sides.mean(-1, keepdim=True)).abs().mean(-1), press[:, :2].mean(-1), press[:, 2], 100 * off[:, 3].abs()], -1)


@torch.no_grad()
def read(share_answers, turns, on):
    kept, forms, builds = [], [], []
    with torch.random.fork_rng(devices=["cuda"]):
        torch.manual_seed(7)
        for part in on.split(AT_ONCE):
            build, rows, batch, slot = begun(part, share_answers)
            told = [sorts(build.raw[batch, slot], build.place[batch, slot], rows)]
            seen = [copied(build)]
            for _ in range(turns):
                build.raw[batch, slot], build.place[batch, slot] = mended(look(build, batch, slot, part))
                held(build)
                told.append(sorts(build.raw[batch, slot], build.place[batch, slot], rows)), seen.append(copied(build))
            kept.append(torch.stack(told)), forms.append(data.form[rows]), builds.append(seen)
    return torch.cat(kept, 1), torch.cat(forms), builds[0]


def copied(build):
    return {name: one.cpu().clone() for name, one in vars(build).items()}


MISS, SIDEWAYS, TURN, STRETCH = 0, SORTS.index("sideways %"), SORTS.index("turn deg"), SORTS.index("stretch %")


def change(one, sort, turn=1):
    better = one[turn, :, sort] - one[0, :, sort]
    return better.mean().item(), 2 * better.std().item() / len(better) ** .5


def groups(form):
    return ("all", form >= 0), ("boxes", form == FORMS.index("box")), ("the rest", form != FORMS.index("box"))


def report(step, turns, on, whose):
    kept = {}
    for title, share_answers in (("the network's own answers", 1), ("copied misses", 0)):
        one, form, _ = kept[title] = read(share_answers, turns, on)
        for which, these in groups(form):
            some = one[:, these]
            print(f"READ {step} {whose} {arm}, {title}, {which} ({these.sum()}), the miss " + " to ".join(f"{x:.3f}" for x in some[:, :, MISS].mean(1).tolist()) + f", better in {100 * (some[-1, :, MISS] < some[0, :, MISS]).float().mean():.0f}%, after one move | "
                  + ", ".join("{} {:.2f} {:+.2f} give or take {:.2f}, middle {:.2f} to {:.2f}".format(sort, some[0, :, i].mean(), *change(some, i), some[0, :, i].median(), some[1, :, i].median()) for i, sort in enumerate(SORTS)), flush=True)
    return kept


def compares(step, kept):
    one, form, _ = kept["copied misses"]
    left = {which: (one[1, these][:, [TURN, STRETCH, SIDEWAYS]].mean(0) / one[0, these][:, [TURN, STRETCH, SIDEWAYS]].mean(0)).tolist() for which, these in groups(form)[:2]}
    passed, hopeless = max(max(share[:2]) for share in left.values()) <= .5, step >= 1000 and min(left["all"]) > .9
    print(f"BAR {'PASSED' if passed else 'NOT PASSED'}: share of the knocked turn, stretch and sideways left on unseen photos after one move, half of turn and stretch at most asked, {left}", flush=True)
    return passed or hopeless


def mends(kept):
    one, form, _ = kept["the network's own answers"]
    fell = {which: {SORTS[i]: change(one[:, these], i) for i in (MISS, TURN, STRETCH)} for which, these in groups(form)[:2]}
    passed = all(by < -give for by, give in fell["all"].values())
    print(f"OWN ANSWERS {'MENDED' if passed else 'NOT MENDED'}: the miss, the turn and the stretch each fall by more than their give or take on unseen photos after one move, {fell}", flush=True)


torch.manual_seed(0)
zoom = Zoom().cuda()
learn = torch.optim.AdamW(zoom.parameters(), lr=HIGHEST, weight_decay=.05)
rate = torch.optim.lr_scheduler.OneCycleLR(learn, HIGHEST, steps, pct_start=.05)
print(f"{TAUGHT} photos learnt, {READ} of them and {READ} unseen read, {loose.sum()} shapes off the floor in all {MANY}, {missing.sum()} of them missing and left out, {len(real_sort)} real misses to copy, {sum(p.numel() for p in zoom.parameters()) / 1e6:.1f} M numbers, ready after {time.time() - started:.0f} s", flush=True)
pool, began, reading, lost, turned, reads = [], time.time(), 0., 0., 0, {}
for step in range(1, steps + 1):
    if step % USES == 1:
        pictures = torch.randint(TAUGHT, (AT_ONCE,), device="cuda")
        build, rows, batch, slot = begun(pictures, REAL)
        close = look(build, batch, slot, pictures)
        pool = pool[-POOL + 1:] + [(close, rows, truth.nearest(close.raw, rows))]
    close, rows, want = pool[torch.randint(len(pool), ())]
    raw, place = mended(close)
    apart = turn_from_6d(raw[:, 8:14]) - turn_from_6d(want[:, 8:14])
    miss = truth.off(torch.cat([raw[:, :8], want[:, 8:]], -1), place, want, rows).mean() + TURN_PULL * apart.square().mean()
    learn.zero_grad(); miss.backward()
    torch.nn.utils.clip_grad_norm_(zoom.parameters(), 1., error_if_nonfinite=True)
    learn.step(), rate.step()
    lost, turned = lost + miss.detach(), turned + len(rows)
    if step % 100 == 0:
        spent = time.time() - began - reading
        print(f"step {step} lesson {lost.item() / 100:.3f}, rate {rate.get_last_lr()[0]:.1e}, {1000 * spent / step:.0f} ms a step, {turned / spent:.0f} turns a second, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True); lost = 0.
    if step in READ_AT or step == steps:
        paused, turns = time.time(), 4 if step == steps else 1
        reads[step] = kept, _ = report(step, turns, unseen, "UNSEEN"), report(step, turns, taught, "TAUGHT"); reading += time.time() - paused
        torch.save(dict(zoom=zoom.state_dict(), read=reads), out / "zoom.pt")
        if compares(step, kept):
            break
mends(kept)
print(f"ENDED after {(time.time() - started) / 60:.0f} minutes, {reading:.0f} s of it reading", flush=True)
