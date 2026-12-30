# How every shape said from photo 1 stands in the other photos of a clip where things move: python -m genpoint3d.model.movement <folder of the clips> <folder of their lessons> <folder of the same photos each read by Pi4 alone> <the one-photo save> <out folder> <steps, or bars> <clips a step> <clips taught> <what is added to the bare look: notes, copies, others, with commas, or bare> <steps read at>
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from genpoint3d.evaluate.score import THRESHOLDS
from genpoint3d.model.more_photos import Walks
from genpoint3d.model.scene import stands_at
from genpoint3d.model.shape_slots import BANDS, FPS, FRAMES, NOTE, turn_from_6d, waves
from genpoint3d.model.simple_shapes import FORMS, WIDTH, Block, kind_starts, two
from genpoint3d.model.whole_picture import RATE, Whole, drawn, in_the_picture, matched, seen_most

LOOKED, GRADED, MOVES, FORGIVEN, HIDDEN_PULLS, SMALLEST, STEPS_APART = 128, 32, .01, .03, .5, .5, 50
ALIKE, SHARP = 10, 20
SCORED_AT = 256


# box: The clips: the first look on photo 1, its marks for every shape in every photo, and the points Pi4 sees in photo 1's frame
class Clips(Walks):
    def __init__(self, clips, folder, alone, save, taught):
        super().__init__(folder, alone, save, taught)
        pieces = [torch.load(piece, weights_only=False, mmap=True) for piece in sorted(Path(folder).glob("*.pt"))]
        for k in ("turned", "stands", "seen_in", "told_in", "body"):
            setattr(self, k, torch.cat([kept[k][seen_most(kept)] for kept in pieces]).cuda())
        painted = [np.load(Path(clips) / f"{name}.scene.npz")["banded"] for name in self.names]
        painted = torch.tensor([bool(painted[i][body - 1]) for i, body in zip(self.picture.tolist(), self.body.tolist())], device="cuda")
        box, _, ball, *_ = range(len(FORMS))
        self.spins = (self.form == box) | painted
        near = self.spots[:, :1024, 3].abs().float().topk(GRADED, largest=False).indices
        starts, stands, along = self.middle[:, None] + self.half[:, None, None] * self.spots.gather(1, near[..., None].expand(-1, -1, 4))[..., :3].float(), self.stands[:, :1], self.turned[:, 0, None, :, 2]
        on_axis = stands + ((starts - stands) * along).sum(-1, keepdim=True) * along * (self.form != ball)[:, None, None]
        self.starts = torch.where(self.spins[:, None, None], starts, on_axis)
        self.turns_true = self.turned @ self.turned[:, :1].transpose(-1, -2)
        self.ends = carried(self.turns_true, self.stands - self.stands[:, :1], self.stands[:, 0], self.starts)
        self.moving = ((self.ends - self.starts[:, None]).norm(dim=-1) / self.starts.norm(dim=-1)[:, None]).amax((1, 2)) > MOVES
        cameras = self.cameras.unflatten(0, (-1, self.many))
        self.to_first = torch.linalg.inv(cameras[:, :1]) @ cameras
        points = self.points.float().mean(2).cuda().unflatten(0, (-1, self.many))
        self.met = points @ self.to_first[..., :3, :3].transpose(-1, -2) + self.to_first[..., None, :3, 3]
        kept = Path(folder).parent / f"marks_passed_{Path(folder).name}_{Path(save).parent.name}_{Path(save).stem}.pt"
        if not kept.exists():
            torch.save(dict(names=self.names, said=self.marked_everywhere(save, alone)), kept)
        kept = torch.load(kept, weights_only=False)
        assert kept["names"] == self.names
        self.marks, self.seen_notes = kept["said"]
        self.marks, self.seen_notes = self.marks.cuda(), self.seen_notes.cuda()
        self.frames = torch.arange(self.many, device="cuda") * (FRAMES // self.many)

    @torch.no_grad()
    def marked_everywhere(self, save, alone):
        kept, some = torch.load(save, weights_only=False, mmap=True)["head"], []
        head = Whole(*(kept[k] for k in ("deep_middle", "deep_spread", "lens_off")), kind_starts, sum(x.shape[-1] for x in self.notes[0]) - NOTE).cuda()
        head.load_state_dict(kept)
        own = [torch.load(Path(alone) / piece.name, weights_only=False, mmap=True) for piece in sorted((Path(alone)).glob("*.pt"))]
        assert [name for one in own for name in one["names"]] == self.names
        points, lens = (torch.cat([one[k] for one in own]) for k in ("points", "lens"))
        for i in range(len(self.names)):
            _, notes = self.notes_of(torch.tensor([i]))
            notes = torch.cat([x[0].cuda() for x in notes[0]], -1)
            with torch.autocast("cuda", torch.bfloat16):
                _, told = head.patches(notes, points[i].cuda(), lens[i].cuda())
            marks = passed_on(self.first[5][i, :, 0], notes[..., -self.notes[0][1].shape[-1]:].float())
            some.append((marks.half().cpu(), (weighed(marks) @ told.float()).cpu()))
        return [torch.stack(one) for one in zip(*some)]

    def told_of(self, clips):
        return [one[clips] for one in self.first], self.marks[clips].float(), self.met[clips], self.seen_notes[clips]


def weighed(marks):
    return nn.functional.logsigmoid(marks).softmax(-1)


# box: The marks passed on: each patch of a photo finds the patches most like it in photo 1 and in the photo before, by DINOv3's notes, and takes their marks
def passed_on(marks, notes):
    notes, sure = nn.functional.normalize(notes - notes.mean((0, 1)), dim=-1), [marks.sigmoid()]
    for t in range(1, len(notes)):
        back = [0, t - 1][:t]
        like, where = (notes[t] @ torch.cat([notes[b] for b in back]).T).topk(ALIKE)
        sure.append((torch.cat([sure[b] for b in back], -1)[:, where] * (like * SHARP).softmax(-1)).sum(-1))
    return torch.stack(sure).clamp(1e-4, 1 - 1e-4).logit()


# box: The shape moved: turned about its middle, then shifted
def carried(turns, shifts, middles, spots):
    return torch.einsum("...tij,...sj->...tsi", turns, spots - middles[..., None, :]) + (middles[..., None, :] + shifts)[..., None, :]


def adds_nothing(block):
    for last in (block.join, block.think[-1]):
        nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)
    return block


# box: The movement round: each shape reads how far what it marks in every photo is from where the shape stood in photo 1, and says how it has shifted and turned
class Movement(nn.Module):
    def __init__(self, adds):
        super().__init__()
        self.adds = adds
        self.how_far, self.how_much = two(6 * (1 + 2 * BANDS)), two(1 + 2 * BANDS)
        self.even_shape, self.even_now, self.even_first, self.even_end = (nn.LayerNorm(WIDTH) for _ in range(4))
        self.now, self.first, self.say = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH), two(WIDTH, 9)
        nn.init.zeros_(self.say[-1].weight), nn.init.zeros_(self.say[-1].bias)
        if "notes" in adds:
            self.even_notes, self.look, self.gate = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.Parameter(torch.zeros(WIDTH))
        if "copies" in adds:
            self.when, self.copies = two(1 + 2 * BANDS), adds_nothing(Block())
            nn.init.zeros_(self.when[-1].weight), nn.init.zeros_(self.when[-1].bias)
        if "others" in adds:
            self.others = adds_nothing(Block())

    def forward(self, first, marks, met, notes, seconds):
        x, _, _, place, _, _, _ = first
        middle, size = stands_at(place)
        far = middle.norm(dim=-1, keepdim=True)
        marks, best = marks.topk(LOOKED, -1)
        weights = weighed(marks)[..., None]
        clip, photo = (torch.arange(n, device=x.device).view(shape) for n, shape in zip(marks.shape, ((-1, 1, 1, 1), (1, -1, 1, 1))))
        away = met[clip, photo, best] - middle[:, None, :, None]
        by_patch = self.how_far(waves(torch.cat([away / far[:, None, :, None], away / size[:, None, :, None]], -1)))
        now = self.even_now((by_patch * weights).sum(-2))
        much = self.how_much(waves(marks.sigmoid().sum(-1, keepdim=True).add(1e-3).log() / 10))
        told = self.even_shape(x)[:, None] + self.now(now) + self.first(self.even_first(now[:, :1])) + much
        if "notes" in self.adds:
            told = told + self.gate * self.look(self.even_notes(notes))
        if "copies" in self.adds:
            told = told + self.when(waves(seconds[:, None] / 2))[:, None]
            told = self.copies(told.transpose(1, 2).flatten(0, 1)).unflatten(0, x.shape[:2]).transpose(1, 2)
        if "others" in self.adds:
            told = self.others(told.flatten(0, 1)).unflatten(0, marks.shape[:2])
        said = self.say(self.even_end(told))
        straight = torch.eye(3, device=x.device)[:2].flatten()
        return turn_from_6d(straight + said[..., 3:]).transpose(1, 2), (said[..., :3] * far[:, None]).transpose(1, 2)


# box: The bar to beat: each shape carried by the middle of the points Pi4 sees under its marks, not turned, kept at its last place while nothing is marked
def carried_by_points(first, marks, met, *_):
    weights = marks.sigmoid() * (marks > 0)
    much = weights.sum(-1)
    at = torch.einsum("ctqp,ctpi->ctqi", weights, met) / much.clamp_min(1e-6)[..., None]
    shifts, seen = torch.zeros_like(at), much >= SMALLEST
    for t in range(1, at.shape[1]):
        shifts[:, t] = torch.where((seen[:, t] & seen[:, 0])[..., None], at[:, t] - at[:, 0], shifts[:, t - 1])
    return stays(first, marks)[0], shifts.transpose(1, 2)


def stays(first, marks, *_):
    clips, photos, shapes = marks.shape[:3]
    return torch.eye(3, device=marks.device).expand(clips, shapes, photos, 3, 3), torch.zeros(clips, shapes, photos, 3, device=marks.device)


def turn_vector(turns):
    skew = torch.stack([turns[..., 2, 1] - turns[..., 1, 2], turns[..., 0, 2] - turns[..., 2, 0], turns[..., 1, 0] - turns[..., 0, 1]], -1) / 2
    sine = skew.norm(dim=-1, keepdim=True)
    angle = torch.atan2(sine, (turns.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2)
    return skew * angle / sine.clamp_min(1e-6)


# box: Which question each true shape seen in photo 1 is, matched once on photo 1's answer
def questions_of(data, clips):
    rows, batch = data.rows_of(clips)
    first = in_the_picture([one[clips] for one in data.first[1:]], data.true_lens[clips])[0]
    which = matched(data, first, rows, batch)
    told = data.told_in[rows] == 0
    return rows[told], which[told], first


# box: How far the true spots of a shape's skin are from where the said movement carries them, as a share of their distance from that photo's camera
def missed(data, rows, which, first, turns, shifts, starts, middles):
    said = carried(turns.flatten(0, 1)[which], shifts.flatten(0, 1)[which], middles, starts)
    eyes = data.to_first[data.picture[rows], :, :3, 3]
    return (said - data.ends[rows]).norm(dim=-1) / (data.ends[rows] - eyes[:, :, None]).norm(dim=-1)


@torch.no_grad()
def read(data, clips, say, title):
    rows, which, first = questions_of(data, clips)
    turns, shifts = (torch.cat(one) for one in zip(*(say(*data.told_of(some), data.frames / FPS) for some in clips.split(8))))
    middles, exists = stands_at(first[2])[0].flatten(0, 1)[which], first[3].flatten()[which] > 0
    placed_off = middles - data.stands[rows, 0]
    true_turns, true_shifts = data.turns_true[rows], truly_shifted(data, rows, middles)
    if say is stays_true:
        turns, shifts = turns.clone(), shifts.clone()
        turns.flatten(0, 1)[which], shifts.flatten(0, 1)[which] = true_turns, true_shifts
    alone = missed(data, rows, which, first, turns, shifts, data.starts[rows], middles)
    whole = missed(data, rows, which, first, turns, shifts, data.starts[rows] + placed_off[:, None], middles)
    ruler = torch.tensor(THRESHOLDS, device=alone.device) / SCORED_AT / data.true_lens[data.picture[rows]][:, None, None, None]
    hits = lambda off: (off[..., None] < ruler).float().mean((-1, -2))
    alone_hits, whole_hits, seen = hits(alone), hits(whole) * exists[:, None], data.seen_in[rows] > 0
    later = torch.arange(data.many, device=seen.device) > 0
    moving, line = data.moving[rows][:, None], [title]
    groups = dict(moving_seen=moving & seen & later, moving_hidden=moving & ~seen & later, still_seen=~moving & seen & later, still_hidden=~moving & ~seen & later)
    said_shift, said_turn, need_turn = shifts.flatten(0, 1)[which], turn_vector(turns.flatten(0, 1)[which]), turn_vector(true_turns)
    for name, some in groups.items():
        if some.any():
            line.append(f"{name} ({some.sum()}): movement {alone_hits[some].mean():.3f}, with its place {whole_hits[some].mean():.3f}, median miss {alone.mean(-1)[some].median() * 100:.1f}%")
    for name, some in groups.items():
        if name.startswith("moving"):
            for what, said, need, can in (("shift", said_shift / middles.norm(dim=-1)[:, None, None], true_shifts / middles.norm(dim=-1)[:, None, None], some), ("turn", said_turn, need_turn, some & data.spins[rows][:, None])):
                if can.any():
                    said, need = said[can], need[can]
                    goes = (said * need).sum() / (said.norm() * need.norm()).clamp_min(1e-9)
                    line.append(f"{name} {what}: goes with the need {goes:.2f}, {(said * need).sum() / need.square().sum():.2f} of it, miss left {(said - need).norm() / need.norm():.2f}")
    print("\n   ".join(line), flush=True)
    return dict(rows=rows, which=which, turns=turns, shifts=shifts, movement=alone_hits, whole=whole_hits, miss=alone.mean(-1), groups=groups)


def truly_shifted(data, rows, middles):
    return carried(data.turns_true[rows], data.stands[rows] - data.stands[rows, :1], data.stands[rows, 0], middles[:, None])[:, :, 0] - middles[:, None]


def stays_true(*told):
    return stays(*told)


BARS = {"NOTHING MOVES": stays, "CARRIED BY PI4'S POINTS": carried_by_points, "MOVED TRULY": stays_true}


def bars(data, clips, title):
    lost = data.told_in[data.rows_of(clips)[0]] > 0
    print(f"{title}: {len(clips)} clips, {(~lost).sum()} shapes seen in photo 1, {lost.sum()} not and left out")
    return {name: read(data, clips, say, f"{title} {name}") for name, say in BARS.items()}


# box: The lesson: the miss of the true spots, soft under 3% of the distance so standing still is not a trap, moving and still shapes pulling as hard, hidden photos half
def lesson(data, clips, say):
    rows, which, first = questions_of(data, clips)
    middles = stands_at(first[2])[0].flatten(0, 1)[which]
    off = missed(data, rows, which, first, *say, data.starts[rows], middles)[:, 1:]
    off = ((off.square() + FORGIVEN ** 2).sqrt() - FORGIVEN).mean(-1)
    pull = torch.where(data.seen_in[rows][:, 1:] > 0, 1., HIDDEN_PULLS)
    moving = data.moving[rows]
    return torch.stack([(off[some] * pull[some]).sum() / pull[some].sum() for some in (moving, ~moving) if some.any()]).mean()


def main(clips, folder, alone, save, out, steps, at_once=0, taught=0, adds="bare", *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = Clips(clips, folder, alone, save, int(taught) or None)
    everyone = torch.arange(len(data.names), device="cuda")
    if steps == "bars":
        torch.save(bars(data, everyone, "ALL"), out / "bars.pt")
        return print(f"ENDED {time.time() - began:.0f}s")
    steps, at_once, taught, reads, seconds = int(steps), int(at_once), int(taught), {int(x) for x in reads}, data.frames / FPS
    unseen, some_taught = everyone[taught:], everyone[:min(taught, len(everyone) - taught)]
    torch.save(bars(data, unseen, "UNSEEN"), out / "bars.pt")
    for add in adds.split("|"):
        torch.manual_seed(0)
        net = Movement(add.split(",")).cuda()
        fast = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=.05)
        rate = torch.optim.lr_scheduler.OneCycleLR(fast, RATE, steps, pct_start=.05)
        print(f"{add}: {taught} clips taught, {len(unseen)} not, {sum(x.numel() for x in net.parameters()) / 1e6:.1f} million numbers", flush=True)
        begun = time.time()
        for step, some in zip(range(1, steps + 1), drawn([0], [taught], [at_once])):
            fast.zero_grad()
            pull = lesson(data, some.cuda(), net(*data.told_of(some.cuda()), seconds))
            pull.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            fast.step(), rate.step()
            if step in (1, 10) or step % STEPS_APART == 0:
                print(f"{add} step {step}: miss {pull.item():.3f} | {(time.time() - begun) / step:.3f}s a step", flush=True)
            if step in reads or step == steps:
                now = {title: read(data, mine, net, f"{add} step {step} {title}") for title, mine in (("TAUGHT", some_taught), ("UNSEEN", unseen))}
                torch.save(dict(net=net.state_dict(), adds=add, first=str(save), step=step, names=data.names, **now), out / f"{add.replace(',', '_')}_{step}.pt")
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
