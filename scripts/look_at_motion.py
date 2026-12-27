# A check of the look-at-motion part on a frozen model: does comparing with the anchor's notes correct the motion since the anchor
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from genpoint3d.model.data import MOVI, listed
from genpoint3d.model.pi4_layers import REGISTERS
from genpoint3d.model.shape_slots import FAR, FAR_CELLS, FRAMES, LENS, LOOK_BLOCKS, LOOK_POINTS, LOOKS, MASK, MOVES_BY, MOVES_FAR, NEAREST, NOTE, PATCHES, PI4_METRES, RATE, WIDTH, Clips, LookBlock, camera_numbers, from_camera, head, kept_model, match, moved_scores, moves_over, on_gpu, rate_share, shuffled_forever, small_in_picture, together, true_masks, turn_from_6d, turned_since, turned_since_start, turning_error_between

ARMS = dict(compares=("pi4motion384",), blanked=("pi4motion384",), geometry=("pi4motion384", "pi4geometry384"))
WINDOW, SHARPNESS, KNOTS = 5, 10.0, 5
KEPT_POINTS, LOSS_POINTS, SCORED, SCORED_AT = 512, 128, 50, (100, 300, 500, 1000, 1500, 2000, 2500)
JUDGED_AT, HALVED, TURNS_UNDER, FELL = 1500, 0.5, 50.0, 3.0


def notes_of(name, kinds):
    return [torch.from_numpy(np.load(MOVI / f"{name}.{kind}.npy")).flatten(1, -2)[:, REGISTERS * (kind == "pi4geometry384"):] for kind in kinds]


class NotesOnly(Dataset):
    def __init__(self, names, kinds):
        self.names, self.kinds = names, kinds

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.names[i], notes_of(self.names[i], self.kinds)


def true_eyes(name):
    return torch.from_numpy(np.linalg.inv(np.load(MOVI / f"{name}.camera.npz")["extrinsics"])[:, :3, 3]).float()


# box: The anchor, per slot: the frame where the slot's own mask is largest, and the present head's answer there
@torch.no_grad()
def frozen_answers(path, names, batch, workers):
    model, kept = kept_model(path), {}
    for start, clips in zip(range(0, len(names), batch), DataLoader(Clips(names, shaped=False), batch, num_workers=workers, collate_fn=together)):
        notes, cameras, truths = on_gpu(*clips)
        slots = []
        hook = model.norm.register_forward_hook(lambda module, given, said: slots.append(said[-1]))
        saids = model(notes, cameras)
        hook.remove()
        for b, (name, said, truth) in enumerate(zip(names[start:], saids, truths)):
            own, groups = match(said, truth, False)
            own, groups = (x[groups < len(truth["points"]) - 1] for x in (own, groups))
            anchor = said.masks[own].sigmoid().sum(-1).argmax(-1)
            some = torch.randperm(truth["points"].shape[1], device=own.device)[:KEPT_POINTS]
            masks = true_masks(truth, groups)
            eyes = true_eyes(name)
            scores = moved_scores(SimpleNamespace(shifts=said.shifts[own]), truth | dict(tracks=SimpleNamespace(world_to_cam=np.load(MOVI / f"{name}.camera.npz")["extrinsics"])), groups)
            each = torch.arange(len(own), device=own.device)
            bodies = dict(slots=slots[-1][b].transpose(0, 1)[own], turns=said.turns[own], shifts=said.shifts[own], anchor=anchor, points=truth["points"][groups][:, some], true_turns=truth["turns"][groups], true_shifts=truth["shifts"][groups], cells=masks.sum((-1, -2)), mask=masks[each, anchor])
            kept[name] = {k: v.cpu() for k, v in bodies.items()} | dict(camera=cameras[b].cpu(), eyes=eyes, scored={k: scores[k].item() for k in ("far_moved_pairs", "far_moved_off_cm")})
    return kept


def bodies_of(kept, names):
    clips = [kept[n] for n in names]
    many = torch.tensor([len(c["anchor"]) for c in clips])
    bodies = {k: torch.cat([c[k] for c in clips]).cuda() for k in ("slots", "turns", "shifts", "anchor", "points", "true_turns", "true_shifts", "cells", "mask")}
    clip = torch.arange(len(clips)).repeat_interleave(many).cuda()
    bodies |= dict(clip=clip, camera=torch.stack([c["camera"] for c in clips]).cuda()[clip], eyes=torch.stack([c["eyes"] for c in clips]).cuda()[clip])
    bodies["seen"] = bodies["cells"] > 0
    bodies["own"] = bodies["points"] @ at(bodies["true_turns"], bodies["anchor"]).transpose(-1, -2)
    return bodies


def at(x, frame):
    return x[torch.arange(len(x), device=x.device), frame]


def far_off(place, camera, anchor):
    return (place - PI4_METRES * at(camera, anchor)[:, 6:]).norm(dim=-1)


# box: Motion since the anchor: the change of the centre over the anchor's distance, and the turn since the anchor
def first_motion(bodies, shifts, turns):
    anchor = bodies["anchor"]
    place = at(shifts, anchor)
    return place, (shifts - place[:, None]) / far_off(place, bodies["camera"], anchor)[:, None, None], turned_since(turns, anchor)


def placed(bodies, place, moved):
    return place[:, None] + far_off(place, bodies["camera"], bodies["anchor"])[:, None, None] * moved


def slow_curve(bodies, size, seed=None):
    draws = torch.Generator("cuda").manual_seed(seed) if seed is not None else None
    curve = F.interpolate(torch.randn(len(bodies["anchor"]), 3, KNOTS, device="cuda", generator=draws), FRAMES, mode="linear", align_corners=True).transpose(1, 2)
    return size * (curve - at(curve, bodies["anchor"])[:, None])


def slow_turns(bodies, size, seed=None):
    return torch.linalg.matrix_exp(torch.linalg.cross(slow_curve(bodies, size, seed)[..., None, :].expand(-1, -1, 3, -1), torch.eye(3, device="cuda").expand(len(bodies["anchor"]), FRAMES, 3, 3)))


# box: Look at motion
class LookAtMotion(nn.Module):
    def __init__(self, kinds, blanked):
        super().__init__()
        self.blanked = blanked
        self.read, self.key = (nn.ModuleList(nn.Sequential(nn.LayerNorm(NOTE), nn.Linear(NOTE, WIDTH)) for _ in kinds) for _ in range(2))
        self.compared = nn.ModuleList(nn.Linear(WINDOW ** 2, WIDTH) for _ in kinds)
        self.nothing_seen = nn.Parameter(torch.randn(WIDTH))
        self.at_anchor = nn.Parameter(torch.randn(WIDTH))
        self.where = nn.Linear(8, WIDTH)
        self.frame = nn.Parameter(torch.randn(FRAMES, 1, WIDTH))
        self.blocks = nn.ModuleList(LookBlock() for _ in range(LOOK_BLOCKS))
        self.correct, self.anchor = (nn.Sequential(nn.LayerNorm(WIDTH), *head(many)) for many in (9, 3))
        for last in (self.correct[-1], self.anchor[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        with torch.no_grad():
            self.correct[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 0]))
        steps = 2 / PATCHES * (torch.arange(WINDOW) - WINDOW // 2)
        self.register_buffer("window", torch.stack(torch.meshgrid(steps, steps, indexing="xy"), -1).flatten(0, 1))

    # box: The anchor's note at each surface point against the 5 x 5 notes around where it lands in frame t
    def compares(self, keys, clip, anchor, landed, inside):
        made = torch.zeros(*landed.shape[:3], WINDOW ** 2, device=landed.device)
        if self.blanked:
            return made
        for b in clip.unique().tolist():
            mine = clip == b
            start = at(landed[mine], anchor[mine])
            note = F.normalize(F.grid_sample(keys[b][anchor[mine]], start[:, None], padding_mode="border", align_corners=False)[:, :, 0], dim=1)
            maps = torch.einsum("gwp,twhk->gtphk", note, F.normalize(keys[b], dim=1))
            around = (landed[mine][..., None, :] + self.window).flatten(0, 2)[:, None]
            made[mine] = F.grid_sample(maps.flatten(0, 2)[:, None], around, padding_mode="border", align_corners=False).view(*maps.shape[:3], -1)
        return SHARPNESS * made * (inside & at(inside, anchor)[:, None])

    def forward(self, notes, bodies, points, place, moved, turned):
        clip, anchor, camera = bodies["clip"], bodies["anchor"], bodies["camera"]
        shifts = placed(bodies, place, moved)
        ahead = torch.einsum("gtij,gpj->gtpi", turned, points)
        seen, centre = from_camera(ahead + shifts[:, :, None], camera), from_camera(shifts[:, :, None], camera)
        depth, size = seen[..., 2:].clamp_min(NEAREST), 2 * points.norm(dim=-1).amax(-1)[:, None, None, None]
        landed = 2 * LENS * seen[..., :2] / depth
        front = -((seen - centre) * F.normalize(centre, dim=-1)).sum(-1, keepdim=True) / size
        inside = (landed.abs() < 1).all(-1, keepdim=True) & (seen[..., 2:] > NEAREST)
        where = torch.cat([(points[:, None] / size).expand_as(ahead), landed.clamp(-2, 2), depth.log(), front, inside.float()], -1)
        x = self.where(where)
        grid = lambda made: made.float().unflatten(2, (PATCHES, PATCHES)).permute(0, 1, 4, 2, 3)
        for note, read, key, compared in zip(notes, self.read, self.key, self.compared):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                full, keys = grid(read(note)), grid(key(note))
            sampled = torch.zeros_like(x)
            for b in clip.unique().tolist():
                sampled[clip == b] = F.grid_sample(full[b], landed[clip == b].transpose(0, 1), padding_mode="border", align_corners=False).permute(2, 0, 3, 1)
            x = x + torch.where(inside, sampled, self.nothing_seen) + compared(self.compares(keys, clip, anchor, landed, inside))
        x = torch.cat([bodies["slots"][:, :, None], x], 2) + self.frame
        x = x + self.at_anchor * (torch.arange(FRAMES, device=anchor.device) == anchor[:, None])[..., None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in self.blocks:
                x = block(x)
        said = x[:, :, 0].float()
        # box: Correct the motion, and the anchor's place
        by = self.correct(said)
        still = (torch.arange(FRAMES, device=anchor.device) != anchor[:, None])[..., None]
        turned = torch.where(still[..., None], turn_from_6d(by[..., :6]) @ turned, turned)
        return place + far_off(place, camera, anchor)[:, None] * self.anchor(said).mean(1), moved + still * by[..., 6:], turned


def losses(bodies, place, moved, turned):
    anchor, some = bodies["anchor"], torch.randint(KEPT_POINTS, (LOSS_POINTS,), device="cuda")
    true_moved, true_turned = bodies["true_shifts"] - at(bodies["true_shifts"], anchor)[:, None], turned_since(bodies["true_turns"], anchor)
    ours = placed(bodies, place, moved) - place[:, None]
    off = torch.einsum("gtij,gpj->gtpi", turned - true_turned, bodies["own"][:, some]) + (ours - true_moved)[:, :, None]
    return dict(place=(place - at(bodies["true_shifts"], anchor)).norm(dim=-1).mean(), moved=(off.square().sum(-1) + 1e-12).sqrt().mean(), turning=(turned - true_turned).square().sum((-1, -2)).mean() / 2)


def sums(bodies, place, moved, turned):
    shifts, true, anchor, seen = placed(bodies, place, moved), bodies["true_shifts"], bodies["anchor"], bodies["seen"]
    first, frames = seen.float().argmax(-1), torch.arange(FRAMES, device="cuda")
    off = (shifts - at(shifts, first)[:, None]) - (true - at(true, first)[:, None])
    ahead = F.normalize(true - bodies["eyes"], dim=-1)
    along = (off * ahead).sum(-1, keepdim=True) * ahead
    error = dict(off=off, sideways=off - along, along=along)
    later = seen & (frames > first[:, None])
    moves = ((true - at(true, first)[:, None]).norm(dim=-1).amax(-1) > MOVES_BY)[:, None]
    rows = dict(far=later & moves_over(true, MOVES_FAR)[:, None], moving=later & moves, still=later & ~moves)
    made = {f"{k}_{row}_cm": (100 * v.norm(dim=-1)[kept].sum().item(), kept.sum().item()) for row, kept in rows.items() for k, v in error.items()}
    truly = turned_since(bodies["true_turns"], anchor)
    filled, still = bodies["cells"] >= FAR_CELLS, torch.eye(3, device="cuda").expand_as(truly)
    from_start, truly_from_start = turned_since_start(turned), turned_since_start(truly)
    far_turn = filled & filled[:, :1] & (turning_error_between(still, truly_from_start) > np.radians(FAR))
    step = lambda t: t[:, 1:] @ t[:, :-1].transpose(-1, -2)
    small = small_in_picture(bodies["cells"], first)
    steps = seen[:, 1:] & seen[:, :-1] & moves_over(true, MOVES_FAR)[:, None]
    from_first, truly_from_first = turned_since(turned, first), turned_since(truly, first)
    split = [(f"{name}{which}", ours, theirs, kept & part) for which, part in (("", torch.ones_like(small)), ("_small", small), ("_large", ~small)) for name, ours, theirs, kept in (("far_turns", from_start, truly_from_start, far_turn), ("far_turns_if_still", still, truly_from_start, far_turn), ("turning_far", from_first, truly_from_first, rows["far"]), ("turning_far_if_still", still, truly_from_first, rows["far"]))]
    for name, ours, theirs, kept in (*split, ("step_far", step(turned), step(truly), steps), ("step_far_if_still", still[:, 1:], step(truly), steps)):
        made[name] = torch.rad2deg(turning_error_between(ours, theirs)[kept]).sum().item(), kept.sum().item()
    lands = lambda points: (lambda s: 2 * LENS * s[..., :2] / s[..., 2:].clamp_min(NEAREST))(from_camera(points[:, None], at(bodies["camera"], anchor)[:, None])[:, 0])
    far, spot = moves_over(true, MOVES_FAR), at(true, anchor)
    slip = PATCHES / 2 * (lands(place[:, None]) - lands(spot[:, None]))[:, 0].norm(dim=-1)
    on = F.grid_sample(bodies["mask"].float()[:, None], lands(bodies["own"] + place[:, None])[:, None], mode="nearest", align_corners=False)[:, 0, 0].mean(-1)
    for name, value in dict(anchor_cm=100 * (place - spot).norm(dim=-1), anchor_patches=slip, anchor_on_mask=on).items():
        made[f"{name}_far"] = value[far].sum().item(), far.sum().item()
    return made


def pooled(each):
    return {k: sum(e[k][0] for e in each) / max(1, sum(e[k][1] for e in each)) for k in each[0]}


def printed(scores):
    return " ".join(f"{k} {v:.3f}" for k, v in scores.items())


# box: Random slow shifts and turns on the training clips (training only), so the start is as wrong as on unseen clips
def start_of(bodies, size, seed=None):
    place, moved, turned = first_motion(bodies, bodies["shifts"], bodies["turns"])
    shift, turn = size
    return place, moved + slow_curve(bodies, shift, seed) / far_off(place, bodies["camera"], bodies["anchor"])[:, None, None], slow_turns(bodies, turn, seed if seed is None else seed + 10_000) @ turned


@torch.no_grad()
def score(look, kept, names, kinds, size, batch, workers):
    look.eval()
    each = []
    for i, (clips, notes) in enumerate(loaded(names, kinds, batch, workers)):
        bodies = bodies_of(kept, clips)
        motion = start_of(bodies, size, seed=i)
        for _ in range(LOOKS):
            motion = look([n.cuda() for n in notes], bodies, bodies["own"][:, :LOOK_POINTS], *motion)
        each.append(sums(bodies, *motion))
    look.train()
    return pooled(each)


def stacked(clips):
    names, notes = zip(*clips)
    return names, [torch.stack(n) for n in zip(*notes)]


def loaded(names, kinds, batch, workers, sampler=None):
    return DataLoader(NotesOnly(names, kinds), batch, sampler=sampler, num_workers=workers, collate_fn=stacked, pin_memory=True)


def start_scores(kept, names, size):
    each = []
    for i in range(0, len(names), 50):
        bodies = bodies_of(kept, names[i:i + 50])
        each.append(sums(bodies, *start_of(bodies, size, seed=i)))
    return pooled(each)


# box: Before training: step 0 is the save's own score, and the true motion through the anchor is perfect
def checked(kept, names):
    saved = sum(kept[n]["scored"]["far_moved_off_cm"] for n in names) / sum(kept[n]["scored"]["far_moved_pairs"] for n in names)
    ours = start_scores(kept, names, (0, 0))["off_far_cm"]
    bodies = bodies_of(kept, names)
    truth = pooled([sums(bodies, *first_motion(bodies, bodies["true_shifts"], bodies["true_turns"]))])
    print(f"the save says {saved:.3f}, through the anchor {ours:.3f}; the true motion scores {printed(truth)}", flush=True)
    assert abs(saved - ours) < 0.05 and truth["off_far_cm"] < 0.05 and truth["anchor_cm_far"] < 0.05 and truth["far_turns"] < 0.1 and truth["step_far"] < 0.1


def size_like_val(kept, names, val):
    start, wanted, size = start_scores(kept, names[:200], (0, 0)), start_scores(kept, val, (0, 0)), [0.0, 0.0]
    for i, (what, high) in enumerate((("off_moving_cm", 5.0), ("far_turns", 3.0))):
        low = 0.0
        for _ in range(12):
            size[i] = (low + high) / 2
            low, high = (size[i], high) if start_scores(kept, names[:200], size)[what] < wanted[what] else (low, size[i])
    print(f"slow shifts of {100 * size[0]:.0f} cm and turns of {np.degrees(size[1]):.0f} degrees: train {printed(start)} | shifted and turned {printed(start_scores(kept, names[:200], size))} | val {printed(wanted)}", flush=True)
    return size


def works(before, now):
    return now["far_turns"] < TURNS_UNDER or now["step_far"] < now["step_far_if_still"] or now["sideways_far_cm"] < HALVED * before["sideways_far_cm"]


def train(arm, kept, names, val, size, args, until):
    torch.manual_seed(0)
    kinds, look = ARMS[arm], LookAtMotion(ARMS[arm], arm == "blanked").cuda()
    learns = torch.optim.AdamW(look.parameters(), RATE, weight_decay=0)
    rate = torch.optim.lr_scheduler.LambdaLR(learns, lambda step: rate_share(step, args.steps))
    on_val = []

    def scored(step):
        for part, some, shift in (("train", names[:SCORED], size), ("val", val, (0, 0))):
            made = score(look, kept, some, kinds, shift, args.batch, args.workers)
            print(f"{arm} score step {step} {part} {printed(made)}", flush=True)
        on_val.append(made)

    scored(0)
    ended = time.time()
    for step, (clips, notes) in zip(range(1, args.steps + 1), loaded(names, kinds, args.batch, args.workers, shuffled_forever(len(names)))):
        waited = time.time() - ended
        notes, bodies = [n.cuda(non_blocking=True) for n in notes], bodies_of(kept, clips)
        motion, made = start_of(bodies, size), []
        learns.zero_grad()
        for _ in range(LOOKS):
            motion = look(notes, bodies, bodies["own"][:, torch.randperm(KEPT_POINTS, device="cuda")[:LOOK_POINTS]], *(m.detach() for m in motion))
            made.append(losses(bodies, *motion))
            sum(made[-1].values()).backward()
        grad = nn.utils.clip_grad_norm_(look.parameters(), args.clip, error_if_nonfinite=True)
        learns.step()
        rate.step()
        if step % 10 == 0:
            print(f"{arm} step {step} {printed({f'{k}_{i}': v.item() for i, m in enumerate(made) for k, v in m.items()})} grad {grad:.2f} {time.time() - ended:.2f}s, {waited:.2f}s waiting, {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)
        if step in SCORED_AT or step == args.steps:
            scored(step)
            torch.save(look.state_dict(), args.out / f"{arm}_{step}.pt")
        if step == until or (until is None and step == JUDGED_AT and on_val[-1]["far_turns"] > on_val[0]["far_turns"] - FELL):
            break
        ended = time.time()
    return on_val, step


def main():
    args = argparse.ArgumentParser()
    args.add_argument("model", type=Path)
    args.add_argument("clips")
    args.add_argument("--val", required=True)
    args.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--steps", type=int, default=3000)
    args.add_argument("--until", type=int)
    args.add_argument("--batch", type=int, default=8)
    args.add_argument("--workers", type=int, default=4)
    args.add_argument("--clip", type=float, default=50.0)
    args.add_argument("--many", type=int)
    args.add_argument("--rescore", type=int, nargs="+", default=[])
    args = args.parse_args()
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    names, val, saved = listed([args.clips])[:args.many], listed([args.val]), args.out / "bodies.pt"
    if not saved.exists():
        torch.save(frozen_answers(args.model, names + val, args.batch, args.workers), saved)
    kept = torch.load(saved)
    names, val = ([n for n in some if len(kept[n]["anchor"])] for some in (names, val))
    checked(kept, val)
    size = size_like_val(kept, names, val)
    for step in args.rescore:
        look = LookAtMotion(ARMS[args.arms[0]], args.arms[0] == "blanked").cuda()
        look.load_state_dict(torch.load(args.out / f"{args.arms[0]}_{step}.pt"))
        for part, some, shift in (("train", names[:SCORED], size), ("val", val, (0, 0))):
            made = score(look, kept, some, ARMS[args.arms[0]], shift, args.batch, args.workers)
            print(f"{args.arms[0]} rescored step {step} {part} {printed(made)}", flush=True)
    for arm in [] if args.rescore else args.arms:
        on_val, args.until = train(arm, kept, names, val, size, args, args.until)
        print(f"{arm} ended at step {args.until}: {'works' if works(on_val[0], on_val[-1]) else 'dropped'}; val {printed(on_val[0])} to {printed(on_val[-1])}", flush=True)
        if arm == "compares" and not works(on_val[0], on_val[-1]):
            break


if __name__ == "__main__":
    main()
