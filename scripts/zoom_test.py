# Does the close look mend a shape better than no window, and are finer dots needed: python scripts/zoom_test.py <lessons.pt> <save> <photo folders, comma between> <out folder> <steps> <own_mistakes, or by_heart: 16 photos, turn and stretch only>
import subprocess, sys, time
from pathlib import Path

import cv2
import torch

import genpoint3d.model.player as P

started = time.time()
from genpoint3d.model.shape_slots import turn_from_6d
from genpoint3d.model.zoom import Close, Zoom
from genpoint3d.model.scene import FORM_COUNTS
from genpoint3d.model.whole_picture import bearing

lessons, save, folders, out, steps, test = sys.argv[1], sys.argv[2], sys.argv[3].split(","), Path(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
assert test in ("own_mistakes", "by_heart")
TAUGHT, UNSEEN, AT_ONCE, HIGHEST, Q, LEARNT = 1000, 64, 16, 1e-3, P.QUESTIONS, dict(own_mistakes=1000, by_heart=16)[test]
out.mkdir(parents=True, exist_ok=True)
some = out / "some.pt"
if not some.exists():
    kept = torch.load(lessons, weights_only=False, mmap=True)
    many, shapes = len(kept["names"]), len(kept["picture"])
    pick = torch.cat([torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:TAUGHT].sort().values, torch.arange(many - UNSEEN, many)])
    new = torch.full((many,), -1); new[pick] = torch.arange(len(pick)); mine = new[kept["picture"]] >= 0
    less = {k: ([v[i] for i in pick] if isinstance(v, list) else v[mine] if len(v) == shapes else v[pick]) for k, v in kept.items() if k == "names" or torch.is_tensor(v) and v.dim() and len(v) in (many, shapes)}
    torch.save(less | dict(picture=new[kept["picture"]][mine]), some); del kept, less
data = P.Lessons([some], [TAUGHT], "kind_dinov3")
photos = torch.stack([torch.from_numpy(cv2.imread(str(next(f for folder in folders if (f := Path(folder).expanduser() / f"{name}.png").exists())))[..., ::-1].copy()) for name in data.names]).cuda()
P.ONCE_MORE, P.MISSING = 0, 0
if test == "by_heart":
    P.NUDGES, P.LEFT_ALONE = (0.,) * 4 + P.NUDGES[4:10] + (0.,) * 5, 0
torch.manual_seed(0)
player, heard = P.Player(save, data.notes[0][1].shape[-1]).cuda().requires_grad_(False), []
hook = player.fix.register_forward_pre_hook(lambda _, told: heard.append(told[0][:, :Q].float()))
see = P.Eyes()
plain_turn, answers = player.turn, []


def heard_turn(notes, points, lens, own, build, view):
    told = plain_turn(notes, points, lens, own, build, view)
    answers.append(P.after_turn(build, told[0], told[1], torch.zeros(len(own), dtype=torch.bool, device="cuda")))
    return told


player.turn = heard_turn
teacher = P.Teacher(data, player, see, 1, 16, ("nudged",))
player.turn = plain_turn
own_answers = P.Build(*(torch.cat(x)[:len(data.names)] for x in zip(*(vars(one).values() for one in answers))))
hook.remove(); knows = torch.cat(heard)[:len(data.names)]
truth, taught, unseen = teacher.truth, torch.arange(min(UNSEEN, LEARNT), device="cuda"), torch.arange(TAUGHT, TAUGHT + UNSEEN, device="cuda")
SORTS = ("sideways %", "distance %", "size %", "turn deg", "stretch %", "rounded", "taper", "bend")
PARTS = ("sideways", "size", "distance", "sides", "presses", "turn")


def held(build):
    build.raw[..., 3:8] = build.raw[..., 3:8].clamp(-1, 1)
    return build


def looked(pictures, build):
    rows, batch = data.rows_of(pictures)
    slot = teacher.whose[rows]
    place, own, notes = build.place[batch, slot], teacher.own[pictures][batch, 0], data.photo(pictures)[0]
    closes = {name: Close.of(place, own, notes, photos[pictures], batch, dots) for name, dots in (("32 dots", 32), ("64 dots", 64))}
    return rows, batch, slot, {"no window": Close(*(0 * x for x in vars(closes["32 dots"]).values()))} | closes


def mended(arm, pictures, build, rows, batch, slot, close):
    raw, place = build.raw[batch, slot], build.place[batch, slot]
    amounts = arm(knows[pictures[batch], slot], raw, place, teacher.own[pictures][batch, 0], close)
    return P.moved(P.Build(raw, place, None, None), amounts)


def sorts(raw, place, rows):
    want = truth.nearest(raw, rows)
    off, sides = place - truth.place[rows], raw[:, :3] - want[:, :3]
    lean = (turn_from_6d(raw[:, 8:14]).mT @ turn_from_6d(want[:, 8:14])).diagonal(dim1=-2, dim2=-1).sum(-1)
    each = torch.stack([100 * off[:, :2].norm(dim=-1) / truth.place[rows, 2].exp(), 100 * off[:, 3].abs(), 100 * (off[:, 2] + sides.mean(-1)).abs(), ((lean - 1) / 2).clamp(-1, 1).acos().rad2deg(),
                        100 * (sides - sides.mean(-1, keepdim=True)).abs().mean(-1), (raw[:, 3:5] - want[:, 3:5]).abs().mean(-1), (raw[:, 5] - want[:, 5]).abs(), (raw[:, 6] - want[:, 6]).abs()], -1)
    one = torch.stack([off[:, :2].norm(dim=-1) / truth.place[rows, 2].exp(), off[:, 2].abs(), off[:, 3].abs()], -1)
    parts = [bearing(one * torch.eye(3, device="cuda")[i]) for i in range(3)] + [FORM_COUNTS[0] * sides.abs().sum(-1), FORM_COUNTS[1] * (raw[:, 3:8] - want[:, 3:8]).abs().sum(-1), FORM_COUNTS[2] * (turn_from_6d(raw[:, 8:14]) - turn_from_6d(want[:, 8:14])).abs().mean((-1, -2))]
    return torch.cat([truth.off(raw, place, want, rows)[:, None], each, torch.stack(parts, -1)], -1)


@torch.no_grad()
def read(name, pictures, turns=1, own=False):
    kept = []
    with torch.random.fork_rng(devices=["cuda"]):
        torch.manual_seed(7)
        for part in pictures.split(AT_ONCE):
            build = held(own_answers[part] if own else teacher.nudged(part))
            rows, batch = data.rows_of(part); slot = teacher.whose[rows]
            counted = (data.kind[rows] > 0) & build.there[batch, slot]
            told = [sorts(build.raw[batch, slot], build.place[batch, slot], rows)]
            for _ in range(turns):
                rows, batch, slot, close = looked(part, build)
                build.raw[batch, slot], build.place[batch, slot] = mended(arms[name], part, build, rows, batch, slot, close[name])
                told.append(sorts(build.raw[batch, slot], build.place[batch, slot], rows))
            kept.append(torch.stack(told)[:, counted])
    return torch.cat(kept, 1)


def said(title, told):
    print(f"  {title}: miss " + " to ".join(f"{x:.2f}" for x in told[..., 0].mean(1).tolist()) + " | " + ", ".join(f"{name} {told[0, :, i].mean():.2f} to {told[-1, :, i].mean():.2f} ({100 * told[-1, :, i].mean() / told[0, :, i].mean():.0f}%)" for i, name in enumerate(SORTS, 1))
          + " | the miss is " + "; ".join(", ".join(f"{part} {x:.2f}" for part, x in zip(PARTS, one.tolist())) for one in (told[0, :, 9:].mean(0), told[-1, :, 9:].mean(0))), flush=True)


noted = sum(x.shape[-1] for x in data.notes[0])
torch.manual_seed(0)
arms = {"no window": Zoom(noted).cuda(), "32 dots": Zoom(noted).cuda(), "64 dots": Zoom(noted, 64).cuda()}
arms["32 dots"].load_state_dict(arms["no window"].state_dict())
learns = {name: torch.optim.AdamW(arm.parameters(), lr=HIGHEST, weight_decay=.05) for name, arm in arms.items()}
rates = {name: torch.optim.lr_scheduler.OneCycleLR(one, HIGHEST, steps, pct_start=.05) for name, one in learns.items()}


def report(step, turns=1):
    for title, pictures in (("TAUGHT", taught), ("UNSEEN", unseen), ("UNSEEN, from the network's own answers", unseen)):
        own = title.endswith("answers")
        print(f"READ {step} {title}")
        told = {name: read(name, pictures, turns, own) for name in arms}
        best = told["no window"][1, :, 0]
        for name, one in told.items():
            said(name, one)
            apart = one[1, :, 0] - best
            print(f"      after one turn {100 * apart.mean() / best.mean():+.0f}% against no window, give or take {200 * apart.std() / len(apart) ** .5 / best.mean():.0f}%")
        if title == "UNSEEN":
            turned = min((one[1, :, 4].mean() / one[0, :, 4].mean()).item() for name, one in told.items() if name != "no window")
    return turned, min(told[name][1, :, 0].mean() for name in ("32 dots", "64 dots")) < best.mean()


print(f"{len(data.names)} photos, {len(data.form)} shapes, ready after {time.time() - started:.0f} s", flush=True)
report(0)
began, reading, took = time.time(), 0., dict.fromkeys(arms, 0.)
for step in range(1, steps + 1):
    pictures = torch.randint(LEARNT, (AT_ONCE,), device="cuda")
    with torch.no_grad():
        build = held(teacher.nudged(pictures))
        rows, batch, slot, close = looked(pictures, build)
        want = truth.nearest(build.raw[batch, slot], rows)
    lost = {}
    for name, arm in arms.items():
        torch.cuda.synchronize(); since = time.time()
        miss = truth.off(*mended(arm, pictures, build, rows, batch, slot, close[name]), want, rows).mean()
        learns[name].zero_grad(); miss.backward()
        torch.nn.utils.clip_grad_norm_(arm.parameters(), 1., error_if_nonfinite=True)
        learns[name].step(), rates[name].step()
        lost[name] = miss.item(); took[name] += time.time() - since
    if step in (1, 5, 50) or step % 100 == 0:
        print(f"step {step} miss " + ", ".join(f"{k} {v:.2f}" for k, v in lost.items()) + f", {AT_ONCE * step / (time.time() - began - reading):.0f} games a second for all, " + ", ".join(f"{k} {1000 * v / step:.0f} ms" for k, v in took.items()) + f" a step, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    if step in (100, 200, 400, steps):
        paused = time.time(); turned, better = report(step, 4 if step == steps else 1); reading += time.time() - paused
        torch.save({name: arm.state_dict() for name, arm in arms.items()}, out / "zoom.pt")
        if step == 400 and not better:
            print("STOPPED: at 400 no window is no worse than either window"); break
if turned > .9:
    (out / "turn_stays_put").touch()
print(subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip(), "ENDED", flush=True)
