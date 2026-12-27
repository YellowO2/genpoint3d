# box: The true list of every shape: one free list a shape and the shared reader, fitted together to the true distances
import argparse
import fcntl
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from genpoint3d.inputs.blocks import LABELS, NOTES, STILL
from genpoint3d.inputs.pi4_tokens import Pi4Reader, saved_tokens, written
from genpoint3d.model.list_reader import READERS

SCENES, OUT = Path.home() / "scratch/cache/blocks384", Path.home() / "outputs/true_lists"
BY_THE_SKIN, REACH, SPREAD = 0.1, 0.9, 0.025
SETTINGS = dict(compact=dict(top=1e-3, top_lists=1e-3, halvings=5, pull=1e-4), plain=dict(top=5e-4, top_lists=1e-3, halvings=4, pull=1e-3))
NEAR, ANYWHERE, ASKED, BESIDE, THIN, WATCHED, TRIES = 60000, 30000, 10000, 0.05, 0.05, 50, 3
SHARES, FEWEST, FEWEST_HELD = 5, 300, 8


def off_by(reader, said, true):
    return torch.where(true.abs() < reader.cut, (said - true).abs(), (reader.cut - true.sign() * said).clamp_min(0)).mean(1) / min(reader.cut, 1)


def signed(corners, faces, at):
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(corners.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    asked = o3d.core.Tensor(at.astype(np.float32))
    return rays.compute_distance(asked).numpy() * np.where(rays.compute_occupancy(asked, nsamples=3).numpy() > 0, -1, 1)


class Pieces:
    def __init__(self, scenes, first, called):
        self.names, spots, parts, self.meshes, self.turns, self.counts, sizes = [f.name.removesuffix(".pieces.npz") for f in sorted(SCENES.glob(f"{called}*.pieces.npz"))[:scenes]], [], [], [], [], [], []
        for name in self.names:
            kept = np.load(SCENES / f"{name}.pieces.npz")
            told = np.concatenate([kept["near"][:first, :NEAR], kept["anywhere"][:first, :ANYWHERE]], 1)
            told = np.take_along_axis(told, told[..., 3].argsort(1)[..., None], 1)
            spots.append(torch.from_numpy(told))
            for row in told[..., 3]:
                low, inside, high = np.searchsorted(row, (-BY_THE_SKIN, 0, BY_THE_SKIN))
                parts.append([[low, high], [0, inside], [inside, len(row)]])
            at, on = np.r_[0, kept["corner_counts"].cumsum()], np.r_[0, kept["face_counts"].cumsum()]
            corners, faces = kept["corners"], kept["faces"]
            self.meshes += [(corners[at[i]:at[i + 1]], faces[on[i]:on[i + 1]]) for i in range(len(told))]
            self.turns += [*kept["turn"][:first]]
            sizes.append(kept["size"][:first])
            self.counts.append(len(told))
        self.spots, self.parts = torch.cat(spots), torch.tensor(np.array(parts), device="cuda")
        size, thin = torch.from_numpy(np.concatenate(sizes)).float().cuda(), -self.spots[:, 0, 3].cuda().float() < THIN
        third = torch.bucketize(size, size.quantile(torch.tensor([1 / 3, 2 / 3], device="cuda")))
        self.groups = dict(thin=thin, small=~thin & (third == 0), middle=~thin & (third == 1), big=~thin & (third == 2))

    def watched(self):
        return torch.cat([rows[torch.linspace(0, len(rows) - 1, min(WATCHED, len(rows))).long()] for held in self.groups.values() if len(rows := held.nonzero()[:, 0])])

    def picked(self, each):
        asked = torch.tensor([0] * (each // 2) + [1] * (each // 4) + [2] * (each // 4), device="cuda")
        first, last = self.parts[:, asked].unbind(-1)
        rows = torch.arange(len(self.spots), device="cuda")[:, None]
        return self.spots[rows, (first + torch.rand(first.shape, device="cuda") * (last - first)).long().minimum(last - 1)].float()

    def exam(self, rows):
        rng, at, held = np.random.default_rng(0), [], []
        for i in rows:
            (corners, faces), turn = self.meshes[i], self.turns[i]
            own = corners @ turn
            at.append((rng.uniform(own.min(0) - BESIDE, own.max(0) + BESIDE, (ASKED, 3)) @ turn.T).astype(np.float32))
            held.append(signed(corners, faces, at[-1]) < 0)
        return torch.from_numpy(np.stack(at)).cuda(), torch.from_numpy(np.stack(held)).cuda()


@torch.no_grad()
def overlap(reader, lists, exam):
    shares = []
    for some, at, held in zip(lists.split(2), exam[0].split(2), exam[1].split(2)):
        said = reader(some, at) < 0
        shares.append((said & held).sum(1) / (said | held).sum(1))
    return torch.cat(shares)


@torch.no_grad()
def capped(lists):
    lists.mul_((1 / lists.norm(dim=1, keepdim=True)).clamp_max(1))


def told(shares, groups):
    said = lambda x: f"median {x.median():.3f} worst {x.min():.3f} under .98 {(x < 0.98).float().mean():.2f} under .9 {(x < 0.9).float().mean():.2f}"
    return " | ".join(f"{name} {len(x)}: {said(x)}" for name, x in [("all", shares), *((name, shares[held]) for name, held in groups.items())] if len(x))


def wrong_starts(reader, lists, pull, pieces):
    rows = pieces.watched()[::10]
    spots, exam, ends = pieces.spots[rows.to(pieces.spots.device)].cuda().float(), pieces.exam(rows.tolist()), {}
    for start, begin in (("its own", lists[rows]), ("nothing", torch.zeros_like(lists[rows])), ("another shape", lists[rows.roll(7)])):
        ends[start] = overlap(reader, torch.cat([fitted(reader, a, b, pull) for a, b in zip(begin.split(5), spots.split(5))]), exam)
        print("from", start, "ends at", " ".join(f"{x:.3f}" for x in ends[start]), f"| {int((ends[start] < ends['its own'] - 0.1).sum())} of {len(rows)} stuck", flush=True)


def train(kind, length, pieces, steps, spots, every, resume):
    torch.manual_seed(0)
    reader, count, way = READERS[kind](length).cuda(), len(pieces.spots), SETTINGS[kind]
    lists = nn.Parameter(torch.randn(count, length, device="cuda") * 0.01 / math.sqrt(length))
    todo = torch.optim.Adam([{"params": [lists], "top": way["top_lists"]}, {"params": [*reader.parameters()], "top": way["top"]}], lr=way["top"], fused=True)
    begin = 0
    if resume:
        kept = torch.load(OUT / f"{kind}_{length}.pt")
        begin = kept["step"] + 1
        reader.load_state_dict(kept["reader"]), todo.load_state_dict(kept["todo"]), lists.data.copy_(kept["lists"])
    watched, pieces.spots = pieces.watched(), pieces.spots.cuda()
    groups, held, walked = {name: held[watched] for name, held in pieces.groups.items()}, 0, False
    exam, each, waited, began = pieces.exam(watched.tolist()), spots // count // 4 * 4, 0, time.time()
    print(kind, length, f"{count} shapes, {each} spots a shape a step, {[int(held.sum()) for held in pieces.groups.values()]} thin, small, middle, big", flush=True)
    for step in range(begin, steps + 1):
        for g in todo.param_groups:
            g["lr"] = g["top"] * 0.5 ** (way["halvings"] * step // (steps + 1))
        points = pieces.picked(each)
        with torch.autocast("cuda", torch.bfloat16):
            said = reader(lists, points[..., :3])
        loss = (off_by(reader, said, points[..., 3]) + way["pull"] * min(1, step / 100) * lists.norm(dim=1)).mean()
        todo.zero_grad(set_to_none=True)
        loss.backward()
        todo.step()
        capped(lists)
        if step % every == 0 or step == steps:
            torch.cuda.synchronize()
            here = time.time()
            shares = overlap(reader, lists[watched], exam)
            torch.save(dict(kind=kind, length=length, reader=reader.state_dict(), lists=lists.detach(), names=pieces.names, counts=pieces.counts, todo=todo.state_dict(), step=step), OUT / f"{kind}_{length}.pt")
            print(f"{kind} {length} step {step} loss {loss.item():.5f} {here - began - waited:.0f} s {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB | {told(shares, groups)}", flush=True)
            if shares.median() > 0.9 and not walked:
                walked = True
                wrong_starts(reader, lists.detach(), way["pull"], pieces)
            waited += time.time() - here
            held = held + 1 if shares.median() >= 0.98 and shares[groups["thin"]].min() >= 0.9 else 0
            if held == 2:
                return


def read(name):
    kept = torch.load(OUT / f"{name}.pt")
    reader = READERS[kept["kind"]](kept["length"]).cuda().requires_grad_(False)
    reader.load_state_dict(kept["reader"])
    return reader, kept["lists"], kept


def judge(name, pieces, hand):
    reader, lists, kept = read(name)
    lists = lists[:sum(pieces.counts)]
    shares = torch.cat([overlap(reader, lists[i:i + 128], pieces.exam(range(i, min(i + 128, len(lists))))) for i in range(0, len(lists), 128)])
    print("judged", name, "step", kept["step"], told(shares, pieces.groups), flush=True)
    if hand:
        hand_over(lists, shares, pieces)
        torch.save(dict(kind=kept["kind"], length=kept["length"], reader=kept["reader"]), SCENES / "reader.pt")


def held_out(name, pieces, hand, together=16):
    reader, _, kept = read(name)
    refit = lambda rows, **way: torch.cat([fitted(reader, torch.zeros(len(some), kept["length"], device="cuda"), pieces.spots[some].cuda().float(), SETTINGS[kept["kind"]]["pull"], **way) for some in rows.split(together)])
    score = lambda lists, rows: torch.cat([overlap(reader, some, pieces.exam(at.tolist())) for some, at in zip(lists.split(128), rows.split(128))])
    rows = torch.arange(len(pieces.spots))
    lists = refit(rows)
    shares = score(lists, rows)
    poor = rows[shares.cpu() < 0.9]
    if len(poor):
        tries = poor.repeat(TRIES)
        slow = refit(tries, each=1024, rate=0.005)
        best, chosen = score(slow, tries).view(TRIES, -1).max(0)
        better, slow = best > shares[poor.cuda()], slow.view(TRIES, len(poor), -1)[chosen, torch.arange(len(poor), device="cuda")]
        poor = poor.cuda()[better]
        lists[poor], shares[poor] = slow[better], best[better]
    print("held-out scenes,", name, "step", kept["step"], told(shares, pieces.groups), flush=True)
    if hand:
        hand_over(lists, shares, pieces)


def hand_over(lists, shares, pieces):
    for scene, some, share in zip(pieces.names, lists.split(pieces.counts), shares.split(pieces.counts)):
        kept_spots = np.load(SCENES / f"{scene}.pieces.npz")
        spots, faced = (np.concatenate([kept_spots[f"near{x}"][:, :8192], kept_spots[f"anywhere{x}"][:, :4096]], 1) for x in ("", "_faced"))
        row = dict(lists=some.cpu().numpy(), overlap=share.cpu().numpy(), spots=spots, faced=faced, **{k: kept_spots[k] for k in ("of", "group", "middle", "size", "frame", "turn") if k in kept_spots})
        written(SCENES / f"{scene}.lists.npz", lambda f: np.savez(f, **row))


def ready(*starts):
    kinds = [{f.name.split(".")[0] for f in SCENES.glob(f"*.{kind}")} for kind in ("lists.npz", "pi4motion384.npy", "pi4camera384.npy")]
    return {start: sum(name.startswith(start) for name in set.intersection(*kinds)) for start in starts}


def enough(until):
    return until.exists() and sum(ready("b0", "b1").values()) >= FEWEST and min(ready("b90", "b95").values()) >= FEWEST_HELD


def go_on_apart(until):
    alone = open("/tmp/lists_beside", "w")
    try:
        fcntl.flock(alone, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return print("the lists are already being made beside the training", flush=True)
    subprocess.Popen([sys.executable, "-u", *sys.argv, "--called", "b", "--until", "/never", "--patient"], stdin=subprocess.DEVNULL, stdout=open(until.parents[1] / "lists_beside.log", "a"), stderr=subprocess.STDOUT, start_new_session=True, pass_fds=[alone.fileno()])


def every_scene(name, together, called, until, share, patient):
    notes, began, made, waiting = Pi4Reader().cuda(), time.time(), True, 0
    while made or patient and waiting:
        time.sleep(0 if made else 60)
        made, waiting = 0, 0
        scenes = sorted((f.name.removesuffix(".scene.npz") for f in SCENES.glob(f"{called}*.scene.npz")), key=lambda n: (n.startswith(STILL), int(n[1:]) % SHARES != share, random.random()))
        for scene in scenes:
            if enough(until):
                go_on_apart(until)
                return print("stopped for the training, scenes ready:", ready("b0", "b1", "b90", "b95"), flush=True)
            try:
                saved_tokens(notes, SCENES, scene, NOTES, LABELS)
                if (SCENES / f"{scene}.lists.npz").exists():
                    continue
                if not (SCENES / f"{scene}.pieces.npz").exists():
                    waiting += 1
                    continue
                held_out(name, Pieces(1, None, scene), True, together)
                made += 1
                print(scene, f"done at {time.time() - began:.0f}s", flush=True)
            except Exception as wrong:
                print("BAD", scene, type(wrong).__name__, wrong, flush=True)
        print(f"{len(scenes)} scenes: {made} made in this pass, {waiting} still without distances", flush=True)


def walk(name, pieces):
    reader, lists, kept = read(name)
    print("walks at step", kept["step"], "| the first", int(pieces.groups["thin"][pieces.watched()[::10]].sum()), "are thin", flush=True)
    wrong_starts(reader, lists, SETTINGS[kept["kind"]]["pull"], pieces)


def fitted(reader, begin, spots, pull, steps=400, each=256, rate=0.01):
    lists = begin.clone().requires_grad_()
    todo = torch.optim.Adam([lists], rate)
    for step in range(steps):
        todo.param_groups[0]["lr"] = rate * (1 + math.cos(math.pi * step / steps)) / 2
        points = spots.gather(1, torch.randint(spots.shape[1], (len(spots), each, 1), device="cuda").expand(-1, -1, 4))
        todo.zero_grad()
        with torch.autocast("cuda", torch.bfloat16):
            said = reader(lists, points[..., :3])
        (off_by(reader, said, points[..., 3]) + pull * lists.norm(dim=1)).sum().backward()
        todo.step()
        capped(lists)
    return lists.detach()


def changed(corners, turn, rng, longer=0.0, degrees=0.0):
    own = corners @ turn
    own[:, np.ptp(own, 0).argmax()] *= 1 + longer
    axis = rng.normal(size=3)
    x, y, z = axis / np.linalg.norm(axis) * math.radians(degrees)
    spun = own @ turn.T @ torch.matrix_exp(torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])).numpy().T
    spun = spun - (spun.max(0) + spun.min(0)) / 2
    return spun / np.linalg.norm(spun, axis=1).max() * REACH


def nudge(name, pieces, count=48):
    reader, lists, kept = read(name)
    rows, rng = torch.linspace(0, len(lists) - 1, count).long().tolist(), np.random.default_rng(1)
    true, gaps = lists[rows], torch.cdist(lists, lists).fill_diagonal_(9)
    print("gap to the nearest other shape", f"median {gaps.amin(1).median():.3f}", "| to any other", f"median {gaps[gaps < 9].median():.3f}", "| size of a list", f"median {lists.norm(dim=1).median():.3f}", flush=True)
    for way, change in (("same", {}), ("a tenth longer", dict(longer=0.1)), ("turned 5 degrees", dict(degrees=5))):
        spots = []
        for i in rows:
            corners, faces = pieces.meshes[i]
            corners = changed(corners, pieces.turns[i], rng, **change)
            a, b, c = corners[faces].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
            on, u, v = rng.choice(len(a), 20000, p=area / area.sum()), np.sqrt(rng.random((20000, 1))), rng.random((20000, 1))
            at = np.concatenate([(1 - u) * a[on] + u * (1 - v) * b[on] + u * v * c[on] + rng.normal(size=(20000, 3)) * SPREAD, rng.uniform(-1, 1, (10000, 3))])
            spots.append(np.concatenate([at, signed(corners, faces, at)[:, None]], 1).astype(np.float32))
        spots = torch.from_numpy(np.stack(spots)).cuda()
        for start, begin in (("its own list", true), ("zero", torch.zeros_like(true))):
            ends = fitted(reader, begin, spots, SETTINGS[kept["kind"]]["pull"])
            off = (ends - true).norm(dim=1)
            with torch.no_grad():
                left = torch.cat([off_by(reader, reader(e, s[..., :3]), s[..., 3]) for e, s in zip(ends.split(8), spots.split(8))])
            nearest = torch.cdist(ends, lists).argmin(1) == torch.tensor(rows, device="cuda")
            print("refit", way, "from", start, f"moved median {off.median():.3f} worst {off.max():.3f}, still nearest its own shape {nearest.float().mean():.2f}, loss left {left.median():.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("todo", choices=("train", "judge", "walk", "nudge", "held_out", "every_scene"))
    p.add_argument("--reader", choices=[*READERS], default="compact"); p.add_argument("--length", type=int, default=64)
    p.add_argument("--called"); p.add_argument("--scenes", type=int, default=24); p.add_argument("--first", type=int)
    p.add_argument("--steps", type=int, default=5000); p.add_argument("--spots", type=int, default=2**17); p.add_argument("--every", type=int, default=250); p.add_argument("--resume", action="store_true")
    p.add_argument("--together", type=int, default=16); p.add_argument("--save"); p.add_argument("--hand", action="store_true")
    p.add_argument("--until", type=Path, default=Path.home() / "scratch/outputs/first_real_training/check/passed"); p.add_argument("--share", type=int, default=0); p.add_argument("--patient", action="store_true")
    args = p.parse_args()
    print(vars(args), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    if args.todo == "every_scene":
        return every_scene(args.save, args.together, args.called or "b", args.until, args.share, args.patient)
    pieces, name = Pieces(args.scenes, args.first, args.called or ("b9" if args.todo == "held_out" else "b0")), args.save or f"{args.reader}_{args.length}"
    if args.todo == "train":
        train(args.reader, args.length, pieces, args.steps, args.spots, args.every, args.resume)
    if args.todo == "judge":
        judge(name, pieces, args.hand)
    if args.todo == "walk":
        walk(name, pieces)
    if args.todo == "nudge":
        nudge(name, pieces)
    if args.todo == "held_out":
        held_out(name, pieces, args.hand)


if __name__ == "__main__":
    main()
