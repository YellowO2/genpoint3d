# box: one shape per pole for the whole video, placed by the camera, drawn in front of the depth of everything else
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.data import STREET
from genpoint3d.model.fourd.drawn import COARSE, Shape, cell_centres, drawn, gap_along, span
from genpoint3d.model.fourd.one_brain import PATCH, borders, on_gpu, street_clip
from genpoint3d.model.fourd.pi4_layers import BLOCKS, Pi4Extended

POLE = 38
WIDTH = 256
HEADS = 8
ROUNDS = 3
PATCHES = 256
WAVES = 6
FARTHEST = 60
LEAST, TALL = 40, 40
RING = 6
OWN_RAYS, NEAR_RAYS = 48, 80
IN_FRONT = 12
STEEP = 20
SUREST = 10
BESIDE = 0.25
MELTED = 0.5
WARMUP = 5


def waves(x):
    turns = x[..., None] * torch.pi * 2.0 ** torch.arange(-2, WAVES - 2, device=x.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


# box: look at the pole's own notes, from every frame at once
class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerDecoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, tokens, memory, absent):
        with torch.autocast("cuda", torch.bfloat16):
            return self.layer(tokens, memory, memory_key_padding_mask=absent)


class OneShape(Pi4Extended):
    def __init__(self):
        super().__init__()
        del self.layers, self.camera
        self.far = copy.deepcopy(self.depth)
        self.read, self.where = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH)), nn.Linear(7 * 2 * WAVES, WIDTH)
        self.tokens = nn.Parameter(torch.randn(COARSE ** 3 + 1, WIDTH))
        self.looks = nn.ModuleList(Look() for _ in range(ROUNDS))
        self.after = nn.LayerNorm(WIDTH)
        self.shape = Shape(0.3 * (cell_centres().norm(dim=-1) - 0.6))
        self.place = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 6))
        nn.init.zeros_(self.place[-1].weight); nn.init.zeros_(self.place[-1].bias)

    def reader(self, head, notes, height, width):
        return head(BLOCKS.feature_pyramid(notes[None], height, width, 5))[0][0, 2]

    def forward(self, b, ts, poles):
        height, width = b["depth"].shape[1:]
        notes = self.geometry(b["start"], BLOCKS.patch_positions(len(b["start"]), height // PATCH, width // PATCH, b["start"].device))[ts, 5:]
        read = lambda head: torch.stack([checkpoint(self.reader, head, one, height, width, use_reentrant=False) for one in notes])
        rest = read(self.depth)
        return rest, self.shapes(notes, read(self.far) - shift_to_metres(rest, b, True).detach(), b, poles) if len(poles) else None

    # box: the pole's distance is read by a copy of the depth reader, averaged over the pole's own pixels
    def shapes(self, notes, far, b, poles):
        world_to_camera, rays = b["cameras"], F.pad(b["rays"].permute(0, 2, 3, 1), (0, 1), value=1.0)
        share = F.avg_pool2d((b["labels"][None] == poles[:, None, None, None]).float(), PATCH).flatten(1)
        middle = F.avg_pool2d(rays.permute(0, 3, 1, 2), PATCH).permute(0, 2, 3, 1)
        away = torch.einsum("tji,thwj->thwi", world_to_camera[:, :3, :3], middle)
        eye = -torch.einsum("tji,tj->ti", world_to_camera[:, :3, :3], world_to_camera[:, :3, 3])
        eye = ((eye - eye[0]) / 10)[:, None, None].expand_as(away)
        place = torch.cat([away, eye], -1).flatten(0, 2)
        most, chosen = share.topk(min(PATCHES, share.shape[1]), 1)
        memory = self.read(notes.flatten(0, 1))[chosen] + self.where(waves(torch.cat([place[chosen], most[..., None]], -1)))
        tokens = self.tokens.expand(len(poles), -1, -1)
        for look in self.looks:
            tokens = checkpoint(look, tokens, memory, most == 0, use_reentrant=False)
        tokens = self.after(tokens.float())
        said = self.place(tokens[:, -1])
        clearest = share.reshape(len(poles), len(notes), -1).sum(2).argmax(1)
        low, high = [torch.stack(end) for end in zip(*[outline(rays[t][b["labels"][t] == p]) for t, p in zip(clearest, poles)])]
        distance = torch.stack([far[t][b["labels"][t] == p].mean() for t, p in zip(clearest, poles)])[:, None]
        ahead = ((low + high) / 2 + F.pad(0.1 * said[:, :2], (0, 1))) * (distance + said[:, 2:3]).exp()
        turn, shift = world_to_camera[clearest, :3, :3], world_to_camera[clearest, :3, 3]
        middles = torch.einsum("oji,oj->oi", turn, ahead - shift)
        across = ((high - low) / 2)[:, [0, 1, 0]] * ahead[:, 2:]
        boxes = (torch.einsum("oji,oj->oi", turn.abs(), across) + BESIDE) * said[:, 3:].exp()
        return seen_from(world_to_camera, middles, boxes, self.shape(tokens[:, :-1])) | {"ahead": ahead, "clearest": clearest, "middles": middles}


def outline(rays):
    return rays.amin(0), rays.amax(0)


def seen_from(world_to_camera, middles, boxes, fields):
    turns = world_to_camera[None, :, :3, :3].expand(len(middles), -1, -1, -1)
    return dict(fields=fields, boxes=boxes, sizes=2 * boxes.norm(dim=-1), turns=turns, centres=torch.einsum("tij,oj->oti", world_to_camera[:, :3, :3], middles) + world_to_camera[:, :3, 3])


def poles_of(b):
    found = []
    for body in b["labels"].unique():
        if b["kinds"][body] == POLE:
            mine = (b["labels"] == body) & (b["depth"] > 0)
            if any(m.sum() >= LEAST and m.any(1).sum() >= TALL and z[m].max() <= FARTHEST for m, z in zip(mine, b["depth"])):
                found.append(body)
    return torch.stack(found)


def true_boxes(b, poles):
    points = F.pad(b["rays"].permute(0, 2, 3, 1), (0, 1), value=1.0) * b["depth"][..., None]
    world = torch.einsum("tji,thwj->thwi", b["cameras"][:, :3, :3], points - b["cameras"][:, None, None, :3, 3])
    ends = [(world[(b["labels"] == p) & (b["depth"] > 0)].amin(0), world[(b["labels"] == p) & (b["depth"] > 0)].amax(0)) for p in poles]
    low, high = [torch.stack(end) for end in zip(*ends)]
    return (low + high) / 2, (high - low) / 2 + BESIDE


def loaded(name, given, ts):
    b = on_gpu(street_clip(name, given, given[ts]))
    b["cameras"] = b["world_to_camera"][ts]
    poles = poles_of(b)
    b["is_pole"] = torch.isin(b["labels"], poles) & (b["depth"] > 0)
    around = F.max_pool2d(torch.stack([(b["labels"] == p).float() for p in poles]), 2 * RING + 1, 1, RING) > 0
    b["own"], b["near"] = [[one.nonzero() for one in kind] for kind in ([(b["labels"] == p) & (b["depth"] > 0) for p in poles], [near & (b["labels"] != p) for near, p in zip(around, poles)])]
    return b, poles, true_boxes(b, poles)


def shift_to_metres(rest, b, behind):
    valid = (b["depth"] > 0) & ~(b["is_pole"] & behind)
    return (rest[valid] - b["depth"][valid].log()).median()


def of_metres(rest, b, behind):
    return rest - shift_to_metres(rest, b, behind)


def each_object(off, labels, valid):
    frames = torch.arange(len(labels), device=labels.device)[:, None, None] * (labels.max() + 1)
    places = (labels + frames)[valid].unique(return_inverse=True)[1]
    counts = torch.bincount(places).float()
    return (torch.zeros(len(counts), device=off.device).index_add(0, places, off[valid].abs()) / counts)[counts >= 20].mean()


def rest_loss(rest, b, behind):
    valid = b["depth"] > 0
    off = torch.where(valid, rest - torch.where(valid, b["depth"], 1).log(), 0)
    if behind:
        in_front, valid = F.relu(-off[b["is_pole"]]).mean(), valid & ~b["is_pole"]
    return off[valid].abs().mean() + each_object(off, b["labels"], valid) + (in_front if behind else 0)


def shape_losses(made, b, poles, boxes):
    middles, halves = boxes
    camera = b["cameras"][made["clearest"]]
    true = torch.einsum("oij,oj->oi", camera[:, :3, :3], middles) + camera[:, :3, 3]
    far = true[:, 2].clamp_min(1)
    placed = (made["ahead"][:, 2].log() - far.log()).abs().mean() + 10 * (made["ahead"][:, :2] / made["ahead"][:, 2:] - true[:, :2] / far[:, None]).abs().mean() + (made["boxes"].log() - halves.log()).abs().mean()
    picks = torch.cat([some[torch.randint(len(some), (count,), device=some.device)] for own, near in zip(b["own"], b["near"]) for some, count in ((own, OWN_RAYS), (near, NEAR_RAYS))])
    which, row, column = picks.unbind(1)
    whose = torch.arange(len(poles), device=picks.device).repeat_interleave(OWN_RAYS + NEAR_RAYS)
    mine = (torch.arange(len(picks), device=picks.device) % (OWN_RAYS + NEAR_RAYS) < OWN_RAYS)
    rays, depth = b["rays"][which, :, row, column], b["depth"][which, row, column]
    depth = torch.where(depth > 0, depth, 1000)
    directions = F.pad(rays, (0, 1), value=1.0)
    told = made | seen_from(b["cameras"], middles, halves, made["fields"])
    with torch.no_grad():
        near, far = [end.gather(0, whose[None])[0] for end in span(told, directions, which)]
        stop = far.minimum(depth - 0.02)
        ahead = near[:, None] + (stop - near)[:, None] * torch.rand(len(near), IN_FRONT, device=near.device)
        thick = 0.5 * (halves[whose].amin(1) - BESIDE).clamp_min(0.03)
        inside = (depth + thick * torch.rand_like(depth))[:, None]
        places = torch.cat([ahead, inside], 1)
    fields = (one_each(told, directions, which, whose, places) * STEEP).clamp(max=SUREST)
    empty = F.softplus(-fields[:, :-1]) * (stop > near)[:, None]
    full = F.softplus(fields[:, -1])[mine]
    hits = one_drawn(made, directions, which, whose, mine, rays)
    met = hits.isfinite()
    off = (hits[met].clamp_min(1e-3).log() - depth[mine][met].log()).abs().clamp_max(0.3)
    return torch.stack([placed, empty.mean() * 4, full.mean(), 3 * off.sum() / met.sum().clamp_min(1)])


def alone(made, o):
    return {k: made[k][o:o + 1] for k in ("fields", "boxes", "sizes", "turns", "centres")}


def one_each(made, directions, which, whose, places):
    return torch.cat([gap_along(alone(made, o), directions[whose == o], which[whose == o], places[whose == o][None])[0] for o in range(len(made["boxes"]))])


def one_drawn(made, directions, which, whose, mine, rays):
    return torch.cat([drawn(alone(made, o), rays[mine & (whose == o)], which[mine & (whose == o)])[0] for o in range(len(made["boxes"]))])


# box: draw the shapes, the nearest surface wins
@torch.no_grad()
def composed(rest, made, b):
    if made is None:
        return rest, torch.zeros_like(rest, dtype=torch.bool)
    front = torch.full_like(rest, torch.inf)
    for t in range(len(rest)):
        rays = b["rays"][t].flatten(1).T
        for some in torch.arange(len(rays), device=rays.device).split(4096):
            front[t].view(-1)[some] = drawn(made, rays[some], torch.full_like(some, t)).amin(0)
    return torch.minimum(rest, front.log()), front.log() < rest


def scores(log_depth, b, poles, is_drawn):
    valid, true = b["depth"] > 0, torch.where(b["depth"] > 0, b["depth"], 1).log()
    off = torch.where(valid, log_depth - true, 0)
    bends, kept, placed, behind = [], [], [], []
    for t in range(len(off)):
        for p in poles:
            mine = (b["labels"][t] == p) & valid[t]
            if mine.sum() < LEAST or mine.any(1).sum() < TALL or b["depth"][t][mine].max() > FARTHEST:
                continue
            here = true[t][mine].median()
            bends.append((off[t][mine].std() * here.exp()).item()); placed.append(off[t][mine].median().abs().item())
            ring = (F.max_pool2d(mine[None].float(), 11, 1, 5)[0] > 0) & ~mine & valid[t] & (true[t] > here + 0.1)
            if ring.sum() >= 20:
                kept.append(((log_depth[t][ring].median() - log_depth[t][mine].median()) / (true[t][ring].median() - here)).item())
                behind.append(off[t][ring].median().item())
    window = lambda x: F.unfold(x[:, None].float(), 5, padding=2).reshape(len(x), 25, *x.shape[1:])
    air = torch.where(window(valid) > 0, (log_depth[:, None] - window(true)).abs(), 9).amin(1) > 0.05
    outline = [(((b["labels"] == p) & is_drawn).sum() / (b["labels"] == p).sum()).item() for p in poles]
    return {"bend m": np.median(bends), "worst tenth m": np.percentile(bends, 90), "place off %": 100 * np.median(placed), "step kept": np.median(kept), "melted %": 100 * np.mean(np.array(kept) < MELTED), "behind off %": 100 * np.median(behind),
            "in the air %": 100 * air[borders(b["depth"]) & valid].float().mean().item(), "all pixels %": 100 * off[valid].abs().mean().item(), "each object %": 100 * each_object(off, b["labels"], valid).item(), "pole pixels drawn": np.mean(outline), "drawn outside poles %": 100 * (is_drawn & ~b["is_pole"]).sum().item() / b["is_pole"].sum().item()}


@torch.no_grad()
def look(model, clips, ts, shapes, path):
    rows, saved = [], {}
    for i, (b, poles, (middles, _)) in enumerate(clips):
        rest, made = model(b, ts, poles if shapes else poles[:0])
        log_depth, is_drawn = composed(of_metres(rest, b, shapes), made, b)
        rows.append(scores(log_depth, b, poles, is_drawn))
        if made:
            camera = b["cameras"][made["clearest"]]
            far = torch.einsum("oj,oj->o", camera[:, 2, :3], middles) + camera[:, 2, 3]
            rows[-1]["shape's distance off %"] = 100 * (made["ahead"][:, 2] / far).log().abs().median().item()
        saved |= {f"{k}{i}": v.cpu().numpy() for k, v in (("log_depth", log_depth), ("rest", of_metres(rest, b, shapes)), ("true", b["depth"]), ("labels", b["labels"]), ("rays", b["rays"]))}
    np.savez(path, **saved)
    return ", ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}" for k in rows[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", default=sorted(f.name.split(".")[0] for f in STREET.glob("*.clip.npz"))); p.add_argument("--plain", action="store_true", help="no shapes: every pixel says its own depth")
    p.add_argument("--steps", type=int, default=200); p.add_argument("--every", type=int, default=20); p.add_argument("--given", type=int, default=6); p.add_argument("--scored", type=int, nargs="+", default=[0, 2, 3, 5])
    p.add_argument("--lr", type=float, default=3e-5); p.add_argument("--new-lr", type=float, default=3e-4); p.add_argument("--seed", type=int, default=0); p.add_argument("--init", type=Path); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed); args.out.mkdir(parents=True, exist_ok=True)
    given, ts = np.linspace(0, 19, args.given).round().astype(int), np.array(args.scored)
    clips = [loaded(name, given, ts) for name in args.clips]
    print([len(poles) for _, poles, _ in clips], "poles", flush=True)
    model = OneShape().cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda"))
    old = [p for n, p in model.named_parameters() if n.startswith(("frame_block", "global_block", "readout", "depth.", "far."))]
    new = [p for n, p in model.named_parameters() if not n.startswith(("frame_block", "global_block", "readout", "depth.", "far."))]
    optimiser = torch.optim.AdamW([{"params": old, "lr": args.lr}, {"params": new, "lr": args.new_lr}], weight_decay=0)
    print("step 0:", look(model, clips, ts, not args.plain, args.out / "step0.npz"), flush=True)
    warming = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda done: min(1, (done + 1) / WARMUP))
    began = time.time()
    for step in range(1, args.steps + 1):
        said = []
        for b, poles, boxes in clips:
            rest, made = model(b, ts, poles[:0] if args.plain else poles)
            terms = rest_loss(of_metres(rest, b, not args.plain), b, not args.plain)[None]
            if made:
                terms = torch.cat([terms, shape_losses(made, b, poles, boxes)])
            (terms.sum() / len(clips)).backward(); said.append(terms.detach())
        nn.utils.clip_grad_norm_(old, 1.0); nn.utils.clip_grad_norm_(new, 1.0)
        optimiser.step(); warming.step(); optimiser.zero_grad()
        if step % 5 == 0 or step == 1:
            print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(("rest", "place", "empty", "full", "drawn"), torch.stack(said).mean(0).tolist())) + f" ({(time.time() - began) / step:.1f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
        if step % args.every == 0:
            print(f"step {step}:", look(model, clips, ts, not args.plain, args.out / f"step{step}.npz"), flush=True)
            torch.save(model.state_dict(), args.out / "model.pt")


if __name__ == "__main__":
    main()
