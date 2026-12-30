# How every shape said from photo 1 stands in the other photos of a clip where things move: python -m genpoint3d.model.movement <folder of the clips> <folder of their lessons> <folder of the same photos each read by Pi4 alone> <the one-photo save> <out folder> <steps> <clips a step> <clips taught> <the arms, separated by |, each: finds, and with commas likeness, copies, others; empty for the bars alone> <steps read at>
import copy
import math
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
from genpoint3d.model.whole_picture import MARKED, RATE, Whole, drawn, in_the_picture, matched, mismarked, seen_most

LOOKED, GRADED, MOVES, FORGIVEN, HIDDEN_PULLS, SMALLEST, STEPS_APART = 128, 32, .01, .03, .5, .5, 50
ALIKE, SHARP, SLOWLY = 10, 20, .1
TOO_SLOW, STILL_ENOUGH, MOVED, FOUND = .5, .95, .05, .95
CUTS = .01, .02, .03, .05, .08, .12, .2, .3
SCORED_AT = 256
CAMERA_JUMPS = {f"b{n}" for n in (300136, 300158, 300168, 300199, 300243, 300302, 300322, 300332, 300337, 300361, 950060, 950086)}


# box: The clips: the first look on photo 1, its marks for every shape in every photo, and the points Pi4 sees in photo 1's frame
class Clips(Walks):
    def __init__(self, clips, folder, alone, save, taught):
        super().__init__(folder, alone, save, taught)
        self.taught = taught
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
        self.gone = ((self.ends - self.starts[:, None]).norm(dim=-1) / self.starts.norm(dim=-1)[:, None]).amax(-1)
        self.moving = self.gone.amax(-1) > MOVES
        cameras = self.cameras.unflatten(0, (-1, self.many))
        self.to_first = torch.linalg.inv(cameras[:, :1]) @ cameras
        points = self.points.float().mean(2).cuda().unflatten(0, (-1, self.many))
        self.met = points @ self.to_first[..., :3, :3].transpose(-1, -2) + self.to_first[..., None, :3, 3]
        head = torch.load(save, weights_only=False, mmap=True)["head"]
        self.looks_like = self.notes[0][1].shape[-1]
        self.head = Whole(*(head[k] for k in ("deep_middle", "deep_spread", "lens_off")), kind_starts, sum(x.shape[-1] for x in self.notes[0]) - NOTE).cuda().requires_grad_(False)
        self.head.load_state_dict(head)
        own = [torch.load(piece, weights_only=False, mmap=True) for piece in sorted(Path(alone).glob("*.pt"))]
        assert [name for one in own for name in one["names"]] == self.names
        self.own_points, self.own_lens = (torch.cat([one[k] for one in own]) for k in ("points", "lens"))
        kept = Path(folder).parent / f"marks_passed_{Path(folder).name}_{Path(save).parent.name}_{Path(save).stem}.pt"
        if not kept.exists():
            torch.save(dict(names=self.names, marks=self.marked_everywhere()), kept)
        kept = torch.load(kept, weights_only=False)
        assert kept["names"] == self.names
        self.marks = kept["marks"].cuda()
        self.frames = torch.arange(self.many, device="cuda") * (FRAMES // self.many)
        self.question = torch.full_like(self.picture, -1)
        torch.manual_seed(0)
        for clips in torch.arange(len(self.names), device="cuda").split(8):
            rows, batch = self.rows_of(clips)
            self.question[rows] = matched(self, self.placed(clips), rows, batch) % self.marks.shape[2]

    # box: Place and size with the lens of the taught clips
    def placed(self, clips):
        return in_the_picture([one[clips] for one in self.first[1:]], self.true_lens[clips])[0]

    @torch.no_grad()
    def patches_everywhere(self, clip):
        _, notes = self.notes_of(torch.tensor([clip]))
        notes = torch.cat([x[0].cuda() for x in notes[0]], -1)
        with torch.autocast("cuda", torch.bfloat16):
            told = self.head.patches(notes, self.own_points[clip].cuda(), self.own_lens[clip].cuda())[1]
        looks = notes[..., -self.looks_like:].float()
        return told.float(), nn.functional.normalize(looks - looks.mean((0, 1)), dim=-1)

    @torch.no_grad()
    def marked_everywhere(self):
        return torch.stack([passed_on(self.first[5][i, :, 0], self.patches_everywhere(i)[1]).half().cpu() for i in range(len(self.names))])

    def told_of(self, clips, finds=None):
        first = [one[clips] for one in self.first]
        marks = self.marks[clips].float() if finds is None else finds(first, *(torch.stack(one) for one in zip(*(self.patches_everywhere(i) for i in clips.tolist()))))
        return first, marks, self.met[clips]

    def truly_marked(self, rows):
        return (self.looks.unflatten(0, (-1, self.many))[self.picture[rows]] == self.within[rows][:, None, None]).float()


def weighed(marks):
    return nn.functional.logsigmoid(marks).softmax(-1)


# box: The marks the bar to beat goes by, passed on by likeness, no part of the network: each patch of a photo finds the patches most like it in photo 1 and in the photo before, by DINOv3's notes, and takes their marks
def passed_on(marks, notes):
    sure = [marks.sigmoid()]
    for t in range(1, len(notes)):
        back = [0, t - 1][:t]
        like, where = (notes[t] @ torch.cat([notes[b] for b in back]).T).topk(ALIKE)
        sure.append((torch.cat([sure[b] for b in back], -1)[:, where] * (like * SHARP).softmax(-1)).sum(-1))
    return torch.stack(sure).clamp(1e-4, 1 - 1e-4).logit()


# box: The shape moved: turned about its middle, then shifted
def carried(turns, shifts, middles, spots):
    return torch.einsum("...tij,...sj->...tsi", turns, spots - middles[..., None, :]) + (middles[..., None, :] + shifts)[..., None, :]


# box: Finding the shape again in every photo: the mark layer, copied from the first look, and what the shape looked like in photo 1 against what each patch looks like
class Finds(nn.Module):
    def __init__(self, head, looks_like):
        super().__init__()
        self.ask, self.key = copy.deepcopy(head.marks).requires_grad_(True)
        self.was_like, self.is_like = nn.Linear(looks_like, WIDTH, bias=False), nn.Linear(looks_like, WIDTH, bias=False)
        nn.init.zeros_(self.was_like.weight)

    def forward(self, first, told, looks):
        was = nn.functional.normalize(weighed(first[5][:, :, 0]) @ looks[:, 0], dim=-1)
        return self.ask(first[0])[:, None] @ self.key(told).transpose(-1, -2) / WIDTH ** .5 + self.was_like(was)[:, None] @ self.is_like(looks).transpose(-1, -2)


# box: Finding the shape again by likeness: photo 1 keeps the first look's marks, and in the later photos each patch takes the marks of the patches of photo 1 that look most like it
class FindsByLikeness(nn.Module):
    def __init__(self, looks_like):
        super().__init__()
        self.look = nn.Linear(looks_like, looks_like, bias=False)
        nn.init.eye_(self.look.weight)
        self.sharp, self.strength = (nn.Parameter(torch.tensor(float(at))) for at in (math.log(SHARP), 1))

    def forward(self, first, told, looks):
        marks = first[5][:, None, :, 0]
        looks = nn.functional.normalize(self.look(looks), dim=-1)
        alike = (looks[:, 1:] @ looks[:, :1].transpose(-1, -2) * self.sharp.exp()).softmax(-1)
        passed = marks.sigmoid() @ alike.transpose(-1, -2)
        return torch.cat([marks, self.strength * (1e-4 + (1 - 2e-4) * passed).logit()], 1)


def adds_nothing(block):
    for last in (block.join, block.think[-1]):
        nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)
    return block


# box: The movement round: each shape reads how far what it marks in every photo is from where the shape stood in photo 1, and says how it has shifted and turned
class Movement(nn.Module):
    def __init__(self, adds, head, looks_like):
        super().__init__()
        self.adds = adds
        self.how_far, self.how_much = two(6 * (1 + 2 * BANDS)), two(1 + 2 * BANDS)
        self.even_shape, self.even_now, self.even_first, self.even_end = (nn.LayerNorm(WIDTH) for _ in range(4))
        self.now, self.first, self.say = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH), two(WIDTH, 9)
        nn.init.zeros_(self.say[-1].weight), nn.init.zeros_(self.say[-1].bias)
        if "copies" in adds:
            self.when, self.copies = two(1 + 2 * BANDS), adds_nothing(Block())
            nn.init.zeros_(self.when[-1].weight), nn.init.zeros_(self.when[-1].bias)
        if "others" in adds:
            self.others = adds_nothing(Block())
        self.finds = FindsByLikeness(looks_like) if "likeness" in adds else Finds(head, looks_like)

    def forward(self, first, marks, met, seconds):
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
        if "copies" in self.adds:
            told = told + self.when(waves(seconds[:, None] / 2))[:, None]
            told = self.copies(told.transpose(1, 2).flatten(0, 1)).unflatten(0, x.shape[:2]).transpose(1, 2)
        if "others" in self.adds:
            told = self.others(told.flatten(0, 1)).unflatten(0, marks.shape[:2])
        said = self.say(self.even_end(told))
        said = said - said[:, :1]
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


def carried_past(cut):
    def say(first, marks, met, *_):
        turns, shifts = carried_by_points(first, marks, met)
        return turns, shifts * (shifts.norm(dim=-1, keepdim=True) > cut * stands_at(first[3])[0].norm(dim=-1)[:, :, None, None])
    return say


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
    told = data.told_in[rows] == 0
    return rows[told], (batch * data.marks.shape[2] + data.question[rows])[told], data.placed(clips)


# box: How far the true spots of a shape's skin are from where the said movement carries them, as a share of their distance from that photo's camera
def missed(data, rows, which, first, turns, shifts, starts, middles):
    said = carried(turns.flatten(0, 1)[which], shifts.flatten(0, 1)[which], middles, starts)
    eyes = data.to_first[data.picture[rows], :, :3, 3]
    return (said - data.ends[rows]).norm(dim=-1) / (data.ends[rows] - eyes[:, :, None]).norm(dim=-1)


@torch.no_grad()
def read(data, clips, say, title, finds=None):
    rows, which, first = questions_of(data, clips)
    turns, shifts, _, by_marks, marks = (torch.cat(one) for one in zip(*((*say(*told, data.frames / FPS), *carried_by_points(*told), told[1].transpose(1, 2)) for told in (data.told_of(some, finds) for some in clips.split(8)))))
    middles, exists = stands_at(first[2])[0].flatten(0, 1)[which], first[3].flatten()[which] > 0
    placed_off = middles - data.stands[rows, 0]
    true_turns = data.turns_true[rows]
    if say is stays_true:
        turns, shifts = turns.clone(), shifts.clone()
        turns.flatten(0, 1)[which], shifts.flatten(0, 1)[which] = true_turns, truly_shifted(data, rows, middles)
    alone = missed(data, rows, which, first, turns, shifts, data.starts[rows], middles)
    whole = missed(data, rows, which, first, turns, shifts, data.starts[rows] + placed_off[:, None], middles)
    ruler = torch.tensor(THRESHOLDS, device=alone.device) / SCORED_AT / data.true_lens[data.picture[rows]][:, None, None, None]
    hits = lambda off: (off[..., None] < ruler).float().mean((-1, -2))
    alone_hits, whole_hits, seen = hits(alone), hits(whole) * exists[:, None], data.seen_in[rows] > 0
    marks_hits = hits(missed(data, rows, which, first, torch.eye(3, device=alone.device).expand_as(turns), by_marks, data.starts[rows], middles))
    marks, true = marks.flatten(0, 1)[which], data.truly_marked(rows)
    marked_right = (weighed(marks) * true).sum(-1)
    later = torch.arange(data.many, device=seen.device) > 0
    moving, line = data.moving[rows][:, None], [title]
    groups = dict(moved_seen=moving & seen & later & (data.gone[rows] > MOVED), moving_seen=moving & seen & later, moving_hidden=moving & ~seen & later, still_seen=~moving & seen & later, still_hidden=~moving & ~seen & later)
    at = data.stands[rows, 0]
    said_shift, true_shifts = carried(turns.flatten(0, 1)[which], shifts.flatten(0, 1)[which], middles, at[:, None])[:, :, 0] - at[:, None], data.stands[rows] - at[:, None]
    said_turn, need_turn = turn_vector(turns.flatten(0, 1)[which]), turn_vector(true_turns)
    for name, some in groups.items():
        if some.any():
            line.append(f"{name} ({some.sum()}): movement {alone_hits[some].mean():.3f}, by its marks alone {marks_hits[some].mean():.3f}, with its place {whole_hits[some].mean():.3f}, median miss {alone.mean(-1)[some].median() * 100:.1f}%" + (f", UNDER {STILL_ENOUGH}: STILL THINGS SHAKE" if name == "still_seen" and alone_hits[some].mean() < STILL_ENOUGH else ""))
    for name, some in (("moving", moving), ("still", ~moving)):
        line.append(f"{name} marks right, photo by photo: " + " ".join(f"{marked_right[:, t][(some & seen)[:, t]].mean():.2f}" for t in range(data.many)))
    much, (pictures, clip) = (marks.sigmoid() * (marks > 0)).sum(-1), data.picture[rows].unique(return_inverse=True)
    taken, known = (torch.zeros(len(pictures), *true.shape[1:], device=true.device).index_reduce_(0, clip, one.float(), "amax") > 0 for one in (marks > 0, true))
    new = (data.looks.unflatten(0, (-1, data.many))[pictures] >= 0) & ~known
    line.append(f"marked though hidden in that photo: {(much >= SMALLEST)[~seen & later].float().mean():.3f} of {(~seen & later).sum()}, though seen {(much >= SMALLEST)[seen & later].float().mean():.3f} | patches of a shape photo 1 did not show, marked by some shape: {taken[:, 1:][new[:, 1:]].float().mean():.3f} of {new[:, 1:].sum()}, patches of what it did {taken[:, 1:][known[:, 1:]].float().mean():.3f}")
    shares, far = {}, middles.norm(dim=-1)[:, None, None]
    for name, some in groups.items():
        if name.startswith("mov"):
            for what, said, need, can in (("shift", said_shift / far, true_shifts / far, some), ("shift by its marks alone", by_marks.flatten(0, 1)[which] / far, true_shifts / far, some), ("turn", said_turn, need_turn, some & data.spins[rows][:, None])):
                if can.any():
                    said, need = said[can], need[can]
                    goes, shares[name, what] = (said * need).sum() / (said.norm() * need.norm()).clamp_min(1e-9), ((said * need).sum() / need.square().sum()).item()
                    line.append(f"{name} {what}: goes with the need {goes:.2f}, {shares[name, what]:.2f} of it, miss left {(said - need).norm() / need.norm():.2f}")
    found = groups["moved_seen"] & (marked_right > FOUND)
    if found.any():
        line.append(f"moved_seen with over {FOUND} of its marks right ({found.sum()}): middle {((said_shift - true_shifts) / far).norm(dim=-1)[found].median() * 100:.1f}% off, {(true_shifts / far).norm(dim=-1)[found].median() * 100:.1f}% needed")
    print("\n   ".join(line), flush=True)
    return dict(shares=shares, clip=data.picture[rows], marks_alone=marks_hits, marked_right=marked_right, rows=rows, which=which, turns=turns, shifts=shifts, movement=alone_hits, whole=whole_hits, miss=alone.mean(-1), groups=groups)


def truly_shifted(data, rows, middles):
    return carried(data.turns_true[rows], data.stands[rows] - data.stands[rows, :1], data.stands[rows, 0], middles[:, None])[:, :, 0] - middles[:, None]


def stays_true(*told):
    return stays(*told)


BARS = {"NOTHING MOVES": stays, "CARRIED BY PI4'S POINTS": carried_by_points, "MOVED TRULY": stays_true}
PAST_THE_CUT = "CARRIED BY PI4'S POINTS, STANDING STILL UNDER THE CUT"


def bars(data, clips, title, cut):
    lost = data.told_in[data.rows_of(clips)[0]] > 0
    print(f"{title}: {len(clips)} clips, {(~lost).sum()} shapes seen in photo 1, {lost.sum()} not and left out")
    return {name: read(data, clips, say, f"{title} {name}") for name, say in (BARS | {PAST_THE_CUT: carried_past(cut)}).items()}


# box: The tougher bar's cut, chosen on taught clips: below it Pi4's points are taken as standing still
def cut_of(data, clips):
    scores = []
    for cut in CUTS:
        told = read(data, clips, carried_past(cut), f"TAUGHT, standing still under {cut}")
        scores.append(sum(told["movement"][told["groups"][name]].mean() for name in ("moving_seen", "still_seen")))
    return CUTS[torch.stack(scores).argmax()]


# box: The gain over another reading, clip by clip on the same clips, with its give or take
def against(now, other, title):
    line = []
    for name, some in now["groups"].items():
        gains = torch.stack([(now["movement"] - other["movement"])[mine].mean() for clip in now["clip"].unique() if (mine := some & (now["clip"] == clip)[:, None]).any()])
        line.append(f"{name} {gains.mean():+.3f} give or take {gains.std() / len(gains) ** .5:.3f}")
    print(f"   {title}: " + ", ".join(line), flush=True)


# box: The lesson: the miss of the true spots, soft under 3% of the distance so standing still is not a trap, moving and still shapes pulling as hard, hidden photos half; and its marks in every photo
def lesson(data, clips, net, seconds):
    told = data.told_of(clips, net.finds)
    say = net(*told, seconds)
    rows, which, first = questions_of(data, clips)
    middles = stands_at(first[2])[0].flatten(0, 1)[which]
    off = missed(data, rows, which, first, *say, data.starts[rows], middles)[:, 1:]
    off = ((off.square() + FORGIVEN ** 2).sqrt() - FORGIVEN).mean(-1)
    pull = torch.where(data.seen_in[rows][:, 1:] > 0, 1., HIDDEN_PULLS)
    moving = data.moving[rows]
    pulls = torch.stack([(off[some] * pull[some]).sum() / pull[some].sum() for some in (moving, ~moving) if some.any()]).mean()
    marks, true = told[1].transpose(1, 2).flatten(0, 1)[which], data.truly_marked(rows)
    return pulls + MARKED * (mismarked(marks, true) + nn.functional.softplus(marks).mean(-1) * (true.sum(-1) == 0)).mean()


def main(clips, folder, alone, save, out, steps, at_once, taught, arms, *reads):
    began, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps, at_once, taught, reads = int(steps), int(at_once), int(taught), {int(x) for x in reads}
    data = Clips(clips, folder, alone, save, taught)
    everyone, seconds = torch.arange(len(data.names), device="cuda"), data.frames / FPS
    jumps = torch.tensor([name in CAMERA_JUMPS for name in data.names], device="cuda")
    learned, unseen, jumped = everyone[:taught][~jumps[:taught]], everyone[taught:][~jumps[taught:]], everyone[taught:][jumps[taught:]]
    some_taught = learned[:len(unseen)]
    cut = cut_of(data, some_taught)
    kept = bars(data, unseen, "UNSEEN", cut)
    torch.save(dict(cut=cut, names=data.names, **kept), out / "bars.pt")
    print(f"the cut is {cut} | ready after {time.time() - began:.0f}s", flush=True)
    same_step = {}
    for arm in arms.split("|") if arms else ():
        torch.manual_seed(0)
        net = Movement(arm.split(","), data.head, data.looks_like).cuda()
        torch.manual_seed(1)
        rates = {RATE: [], RATE * SLOWLY: []}
        for name, weight in net.named_parameters():
            rates[RATE * SLOWLY if name == "finds.look.weight" else RATE].append(weight)
        rates = {at: weights for at, weights in rates.items() if weights}
        fast = torch.optim.AdamW([dict(params=weights) for weights in rates.values()], lr=RATE, weight_decay=.05)
        rate = torch.optim.lr_scheduler.OneCycleLR(fast, list(rates), steps, pct_start=.05)
        print(f"{arm}: {len(learned)} clips taught, {len(unseen)} not, {len(jumped)} read apart as Pi4's camera jumps, {sum(x.numel() for x in net.parameters()) / 1e6:.1f} million numbers", flush=True)
        spent = 0
        for step, some in zip(range(steps + 1), drawn([0], [len(learned)], [at_once])):
            begun = time.time()
            if step:
                fast.zero_grad()
                pull, halves = 0, learned[some.cuda()].chunk(2)
                for half in halves:
                    part = lesson(data, half, net, seconds) / len(halves)
                    part.backward()
                    pull += part.detach()
                nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                fast.step(), rate.step()
                pull = pull.item()
                spent += time.time() - begun
            if step in (1, 10) or step and step % STEPS_APART == 0:
                print(f"{arm} step {step}: miss {pull:.3f} | {spent / step:.3f}s a step | {torch.cuda.max_memory_allocated() / 1e9:.1f} GB at most", flush=True)
                assert step < STEPS_APART or spent / step < TOO_SLOW
            if step in reads | {0, steps}:
                now = {title: read(data, mine, net, f"{arm} step {step} {title}", net.finds) for title, mine in (("TAUGHT", some_taught), ("UNSEEN", unseen))}
                if len(jumped):
                    now["CAMERA JUMPS"] = read(data, jumped, net, f"{arm} step {step} UNSEEN, PI4'S CAMERA JUMPS", net.finds)
                torch.save(dict(net=net.state_dict(), arm=arm, first=str(save), step=step, names=data.names, **now), out / f"{arm.replace(',', '_')}_{step}.pt")
                for name, other in (kept | same_step.setdefault(step, {}) | {"ITS MARKS ALONE": dict(movement=now["UNSEEN"]["marks_alone"])}).items():
                    against(now["UNSEEN"], other, f"UNSEEN over {name}")
                same_step[step][arm] = now["UNSEEN"]
    print(f"ENDED {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
