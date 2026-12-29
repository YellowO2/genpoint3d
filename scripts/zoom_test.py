# Does the close look mend a nudged shape, sort by sort, and does it use its own drawing: python scripts/zoom_test.py <lessons.pt> <save> <photo folders, comma between> <out folder> <steps, or look>
import subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

import genpoint3d.model.player as P

started = time.time()
from genpoint3d.model.shape_slots import turn_from_6d
from genpoint3d.model.zoom import DOTS, Close, Window, Zoom, cut, edges

lessons, save, folders, out, steps = sys.argv[1], sys.argv[2], sys.argv[3].split(","), Path(sys.argv[4]), sys.argv[5]
TAUGHT, UNSEEN, AT_ONCE, HIGHEST, Q = 1000, 64, 16, 1e-3, P.QUESTIONS
out.mkdir(parents=True, exist_ok=True)
some = out / "some.pt"
if not some.exists():
    kept = torch.load(lessons, weights_only=False, mmap=True)
    many, shapes = len(kept["names"]), len(kept["picture"])
    pick = torch.cat([torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:TAUGHT].sort().values, torch.arange(many - UNSEEN, many)])
    new = torch.full((many,), -1); new[pick] = torch.arange(len(pick)); mine = new[kept["picture"]] >= 0
    less = {k: ([v[i] for i in pick] if isinstance(v, list) else v[mine] if len(v) == shapes else v[pick]) for k, v in kept.items() if k == "names" or torch.is_tensor(v) and v.dim() and len(v) in (many, shapes)}
    torch.save(less | dict(picture=new[kept["picture"]][mine]), some); del kept, less
data = P.Lessons(some, TAUGHT, "kind_dinov3")
photos = torch.stack([torch.from_numpy(cv2.imread(str(next(f for folder in folders if (f := Path(folder).expanduser() / f"{name}.png").exists())))[..., ::-1].copy()) for name in data.names]).cuda()
P.ONCE_MORE, P.MISSING, P.NUDGES = 0, 0, (.085, .085, .4, .12) + P.NUDGES[4:10] + (.3, .3, .3, .3, 0.)
torch.manual_seed(0)
player, heard = P.Player(save, data.notes[1].shape[-1]).cuda().requires_grad_(False), []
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
truth, taught, unseen = teacher.truth, torch.arange(UNSEEN, device="cuda"), torch.arange(TAUGHT, TAUGHT + UNSEEN, device="cuda")
SORTS = ("sideways %", "distance %", "size %", "turn deg", "stretch %", "rounded", "taper", "bend")


def held(build):
    build.raw[..., 3:8] = build.raw[..., 3:8].clamp(-1, 1)
    return build


def looked(pictures, build):
    rows, batch = data.rows_of(pictures)
    slot = teacher.whose[rows]
    return rows, batch, slot, Close.of(see, build, teacher.own[pictures], data.photo(pictures)[0], photos[pictures], batch, slot)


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
    return torch.cat([truth.off(raw, place, want, rows)[:, None], each], -1)


@torch.no_grad()
def read(arm, pictures, eyes, turns=1, own=False):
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
                build.raw[batch, slot], build.place[batch, slot] = mended(arm, part, build, rows, batch, slot, eyes(close))
                told.append(sorts(build.raw[batch, slot], build.place[batch, slot], rows))
            kept.append(torch.stack(told)[:, counted])
    return torch.cat(kept, 1)


def said(title, told):
    print(f"  {title}: miss " + " to ".join(f"{x:.2f}" for x in told[..., 0].mean(1).tolist()) + " | " + ", ".join(f"{name} {told[0, :, i].mean():.2f} to {told[-1, :, i].mean():.2f} ({100 * told[-1, :, i].mean() / told[0, :, i].mean():.0f}%)" for i, name in enumerate(SORTS, 1)), flush=True)


if steps == "look":
    tiles = []
    for build in (teacher.true_scene(unseen[:8]), held(teacher.nudged(unseen[:8]))):
        rows, batch = data.rows_of(unseen[:8]); slot = teacher.whose[rows]; own = teacher.own[unseen[:8]]
        window = Window.around(build.place[batch, slot], own[batch, 0])
        dots = cut(photos[unseen[:8]].permute(0, 3, 1, 2).float(), batch, window.spots(DOTS * 3))
        close = Close.of(see, build, own, data.photo(unseen[:8])[0], photos[unseen[:8]], batch, slot)
        edge = close.edges.repeat_interleave(3, 2).repeat_interleave(3, 3)
        drawn = torch.where(edge[:, :1] > 0, torch.tensor([255., 0, 0], device="cuda").view(1, 3, 1, 1), dots)
        coarse = (255 * (close.dots + .5)).repeat_interleave(3, 2).repeat_interleave(3, 3)
        apart = close.apart.norm(dim=1, keepdim=True); apart = (255 * apart / 40).clamp(0, 255).expand(-1, 3, -1, -1).repeat_interleave(12, 2).repeat_interleave(12, 3)
        tiles.append(torch.cat([coarse, drawn, 255 * edge[:, 1:].expand(-1, 3, -1, -1), apart], 2)[:24])
    sheet = torch.cat([torch.cat(list(row), 2) for row in tiles], 1).byte().permute(1, 2, 0).cpu().numpy()
    cv2.imwrite(str(out / "look.png"), cv2.resize(sheet[..., ::-1].copy(), None, fx=.8, fy=.8))

steps = 5 if steps == "look" else int(steps)
LEFT_OUT = {"everything": (), "no edges": ("edges",), "edges only": ("apart",), "photo only": ("edges", "apart")}
eyes = {name: lambda close, parts=parts: close.without(*parts) for name, parts in LEFT_OUT.items()}
arms = {name: Zoom(data.notes[0].shape[-1] + data.notes[1].shape[-1], data.notes[1].shape[-1]).cuda() for name in LEFT_OUT}
A = arms["everything"]
for arm in arms.values():
    arm.load_state_dict(A.state_dict())
learns = {name: torch.optim.AdamW(arm.parameters(), lr=HIGHEST, weight_decay=.05) for name, arm in arms.items()}
rates = {name: torch.optim.lr_scheduler.OneCycleLR(one, HIGHEST, steps, pct_start=.05) for name, one in learns.items()}


def report(step, turns=1):
    for title, pictures in (("TAUGHT", taught), ("UNSEEN", unseen), ("UNSEEN, from the network's own answers", unseen)):
        own = title.endswith("answers")
        print(f"READ {step} {title}")
        told = {name: read(arm, pictures, eyes[name], turns, own) for name, arm in arms.items()}
        best = told["everything"][1, :, 0]
        for name, one in told.items():
            said(name, one)
            apart = one[1, :, 0] - best
            print(f"      after one turn {100 * apart.mean() / best.mean():+.0f}% against everything, give or take {200 * apart.std() / len(apart) ** .5 / best.mean():.0f}%")
        said("everything, its build blanked", read(A, pictures, eyes["photo only"], own=own))


print(f"{len(data.names)} photos, {len(data.form)} shapes, ready after {time.time() - started:.0f} s", flush=True)
report(0)
began, reading = time.time(), 0.
for step in range(1, steps + 1):
    pictures = torch.randint(TAUGHT, (AT_ONCE,), device="cuda")
    with torch.no_grad():
        build = held(teacher.nudged(pictures))
        rows, batch, slot, close = looked(pictures, build)
        want = truth.nearest(build.raw[batch, slot], rows)
    lost = {}
    for name, arm in arms.items():
        miss = truth.off(*mended(arm, pictures, build, rows, batch, slot, eyes[name](close)), want, rows).mean()
        learns[name].zero_grad(); miss.backward()
        torch.nn.utils.clip_grad_norm_(arm.parameters(), 1., error_if_nonfinite=True)
        learns[name].step(), rates[name].step()
        lost[name] = miss.item()
    if step in (1, 5, 50) or step % 100 == 0:
        print(f"step {step} miss " + ", ".join(f"{k} {v:.2f}" for k, v in lost.items()) + f", {AT_ONCE * step / (time.time() - began - reading):.0f} games a second for all, card {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    if step in (100, 200, 400, 700, steps):
        paused = time.time(); report(step, 4 if step == steps else 1); reading += time.time() - paused
        torch.save({name: arm.state_dict() for name, arm in arms.items()}, out / "zoom.pt")
print(subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip(), "ENDED", flush=True)
