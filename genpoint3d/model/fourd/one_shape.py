# box: one brain, and every object made once, on the pixels of the frame where it looks biggest (kept_once.py), drawn from there into every frame
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.data import STREET
from genpoint3d.model.fourd.kept_once import biggest, drawn, pieces, points_in_world, sheets, thickness
from genpoint3d.model.fourd.one_brain import PATCH, borders, on_gpu, street_clip, true_rays
from genpoint3d.model.fourd.pi4_layers import BLOCKS, Pi4Extended

POLE = 38
TILE = 8
WIDER = 0.5
SHARPER = 2
FINE = SHARPER * PATCH
WIDTH = 256
HEADS = 8
ROUNDS = 3
WAVES = 6
FARTHEST = 60
LEAST, TALL = 40, 40
MELTED = 0.5
FLAT = 0.01
WARMUP = 5
MOVED = 0.2
BRAIN = ("frame_block", "global_block", "readout", "depth.", "frame_gates", "global_gates")


def waves(x):
    turns = x[..., None] * torch.pi * 2.0 ** torch.arange(-2, WAVES - 2, device=x.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


# box: a sticker's tokens talk to each other, then read the sticker's own notes from every frame
class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerDecoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, tokens, memory, not_mine, not_my_notes):
        with torch.autocast("cuda", torch.bfloat16):
            return self.layer(tokens[None], memory[None], tgt_mask=not_mine, memory_mask=not_my_notes)[0]


class OneShape(Pi4Extended):
    def __init__(self):
        super().__init__()
        del self.layers, self.camera
        self.read, self.where = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH)), nn.Linear(10 * 2 * WAVES, WIDTH)
        self.looks = nn.ModuleList(Look() for _ in range(ROUNDS))
        self.bumps = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, FINE ** 2))
        nn.init.zeros_(self.bumps[-1].weight); nn.init.zeros_(self.bumps[-1].bias)

    def reader(self, notes, height, width):
        return self.depth(BLOCKS.feature_pyramid(notes[None], height, width, 5))[0][0, 2]

    def forward(self, b):
        height, width = b["depth"].shape[1:]
        notes = self.geometry(b["start"], BLOCKS.patch_positions(len(b["start"]), height // PATCH, width // PATCH, b["start"].device))[:, 5:]
        rest = torch.stack([checkpoint(self.reader, one, height, width, use_reentrant=False) for one in notes])
        return rest, self.stickers(notes.flatten(0, 1), rest, b["sheet"])

    # box: each sticker is a flat sheet laid on what the depth reader says of its own pixels, plus the bumps its tokens say
    def stickers(self, notes, rest, s):
        own = self.read(notes)
        memory = own[s["note"]] + self.where(waves(s["note_at"]))
        tokens = torch.where(s["at_home"][:, None], own[s["home_note"]], 0) + self.where(waves(s["token_at"]))
        for look in self.looks:
            tokens = checkpoint(look, tokens, memory, s["token_piece"][:, None] != s["token_piece"], s["token_piece"][:, None] != s["note_piece"], use_reentrant=False)
        bumps = self.bumps(tokens.float())[s["token"], s["inner"]]
        return flat(-rest.flatten()[s["seen"]], s) - bumps


def summed(values, names, count):
    return torch.zeros(count, *values.shape[1:], device=values.device).index_add(0, names, values)


# the flat sheet through the depth reader's answers on a piece's own pixels: 1 / depth is linear in the picture
def flat(log_near, s):
    count, piece, u = s["count"], s["seen_piece"], s["seen_uv"]
    n = summed(torch.ones_like(log_near), piece, count).clamp_min(1)
    middle = summed(log_near, piece, count) / n
    y = (log_near - middle[piece]).clamp(-3, 3).exp()
    level = summed(y, piece, count) / n
    square = summed(u[:, :, None] * u[:, None], piece, count) / n[:, None, None] + FLAT * torch.eye(2, device=u.device)
    slope = torch.linalg.solve(square, summed(u * (y - level[piece])[:, None], piece, count) / n[:, None])
    tilt = level[s["piece"]] + (slope[s["piece"]] * s["uv"]).sum(1)
    return -(tilt.clamp_min(0.1).log() + middle[s["piece"]])


# every place on every sticker: which piece, which token, where on it, and its true depth
def laid_out(b):
    depth, rays, cameras = b["sharp_depth"], b["sharp_rays"], b["world_to_camera"]
    T, height, width = depth.shape
    grid = (height // FINE, width // FINE)
    b["moves"] = moves(b)
    back = torch.linalg.inv(b["moves"])[b["sharp_labels"], torch.arange(T, device=depth.device)[:, None, None]]
    world = torch.einsum("thwij,thwj->thwi", back[..., :3, :3], points_in_world(depth, rays, cameras)) + back[..., :3, 3]
    piece = pieces(b["sharp_labels"], world, depth > 0, TILE)
    owner = biggest(piece)
    b["whose"] = torch.zeros(len(owner), dtype=torch.long, device=depth.device).scatter_(0, piece[depth > 0], b["sharp_labels"][depth > 0])
    layers, focal, middle = sheets(depth, world, piece, owner, rays, cameras[owner] @ b["moves"][b["whose"], owner], WIDER)
    near, kept = [torch.stack(one) for one in zip(*layers)]
    layer, home, row, column = (kept >= 0).nonzero(as_tuple=True)
    name = kept[layer, home, row, column]
    across = kept.shape[3] // FINE
    cell = ((layer * T + home) * (kept.shape[2] // FINE) + row // FINE) * across + column // FINE
    pairs, token = (name * (cell.max() + 1) + cell).unique(return_inverse=True)
    count = len(owner)
    in_layer = layer == 0
    place = torch.stack([column, row], 1).float()
    centre = summed(place[in_layer], name[in_layer], count) / summed(torch.ones_like(place[in_layer]), name[in_layer], count).clamp_min(1)
    apart = place - centre[name]
    size = torch.zeros(count, device=place.device).scatter_reduce(0, name[in_layer], apart[in_layer].abs().amax(1), "amax").clamp_min(1)
    uv = apart / size[name, None]
    pad = (int(WIDER * height), int(WIDER * width))
    in_row, in_column = row - pad[0], column - pad[1]
    inside = (in_row >= 0) & (in_row < height) & (in_column >= 0) & (in_column < width)
    note = (home * grid[0] + in_row.clamp(0, height - 1) // FINE) * grid[1] + in_column.clamp(0, width - 1) // FINE
    each = summed(torch.ones_like(size[name]), token, len(pairs))[:, None]
    average = lambda values: summed(values, token, len(pairs)) / each
    eye = -torch.einsum("tji,tj->ti", cameras[:, :3, :3], cameras[:, :3, 3])
    eye = (eye - eye[0]) / 10
    looking = lambda frame, spot: torch.einsum("nji,nj->ni", cameras[frame, :3, :3], F.pad(spot, (0, 1), value=1.0))
    first = torch.zeros(len(pairs), dtype=torch.long, device=token.device).scatter_(0, token, torch.arange(len(token), device=token.device))
    kind = torch.stack([layer.float(), (size[name] / SHARPER).log() / 5], 1)
    token_at = torch.cat([looking(home[first], average((place - middle[home]) / focal[home])), eye[home[first]], average(uv).clamp(-3, 3), kind[first]], 1)
    t, r, c = (piece >= 0).nonzero(as_tuple=True)
    whose = piece[t, r, c]
    spot = (t * grid[0] + r // FINE) * grid[1] + c // FINE
    seen_pairs, which, many = (whose * (spot.max() + 1) + spot).unique(return_inverse=True, return_counts=True)
    note_piece, note_spot = seen_pairs // (spot.max() + 1), seen_pairs % (spot.max() + 1)
    ray = summed(rays[t, :, r, c], which, len(seen_pairs)) / many[:, None]
    frame = note_spot // (grid[0] * grid[1])
    note_at = torch.cat([looking(frame, ray), eye[frame], torch.zeros_like(ray), torch.full_like(ray[:, :1], 2), (many / FINE ** 2)[:, None].float()], 1)
    seen = in_layer & inside
    b["pieces"], b["owner"] = piece, owner
    b["sheet"] = dict(count=count, piece=name, token=token, inner=(row % FINE) * FINE + column % FINE, uv=uv, true=-near[layer, home, row, column].log(), place=(layer, home, row, column), shape=near.shape, kept=kept, focal=focal, middle=middle,
                      token_piece=name[first], token_at=token_at, home_note=note[first], at_home=inside[first], note=note_spot, note_piece=note_piece, note_at=note_at,
                      seen=((home * (height // SHARPER) + in_row // SHARPER) * (width // SHARPER) + in_column // SHARPER)[seen], seen_piece=name[seen], seen_uv=uv[seen], first=layer == 0)
    return b


# where each thing has gone since the frame where it looks biggest, from its true box; still things have not moved
def moves(b):
    T, inverse = len(b["world_to_camera"]), torch.linalg.inv
    placed = inverse(b["world_to_camera"])[None] @ b["boxes"]
    seen = torch.stack([torch.bincount(one[z > 0], minlength=len(placed)) for one, z in zip(b["sharp_labels"], b["sharp_depth"])])
    first = placed[torch.arange(len(placed), device=placed.device), seen.argmax(0)]
    missing, still = first.isnan().flatten(1).any(1), torch.eye(4, device=placed.device)
    gone = placed @ inverse(torch.where(missing[:, None, None], still, first))[:, None]
    path = placed[..., :3, 3]
    moved = ~missing & ((path.nan_to_num(-torch.inf).amax(1) - path.nan_to_num(torch.inf).amin(1)).norm(dim=-1) > MOVED)
    known = moved[:, None] & gone.isfinite().flatten(2).all(-1)
    return torch.where(known[..., None, None], gone, still)


def poles_of(b):
    found = []
    for body in b["labels"].unique():
        if b["kinds"][body] == POLE:
            mine = (b["labels"] == body) & (b["depth"] > 0)
            if any(m.sum() >= LEAST and m.any(1).sum() >= TALL and z[m].max() <= FARTHEST for m, z in zip(mine, b["depth"])):
                found.append(body)
    return torch.stack(found)


def loaded(name, given):
    b = on_gpu(street_clip(name, given, given))
    sharp, saved = np.load(STREET / f"{name}.sharp.npz"), np.load(STREET / f"{name}.clip.npz")
    b["sharp_depth"], b["sharp_labels"] = [torch.from_numpy(sharp[kind][given]).cuda() for kind in ("depth", "labels")]
    b["sharp_labels"] = b["sharp_labels"].long() + 1
    b["sharp_rays"] = torch.from_numpy(true_rays(np.repeat(saved["K"][None], len(given), 0), saved["hw"], b["sharp_depth"].shape[1:])).cuda()
    same = b["sharp_rays"][:, :, SHARPER // 2::SHARPER, SHARPER // 2::SHARPER]
    assert (same - b["rays"]).abs().max() < 1e-5, "the sharp pixels and the pixels do not point the same way"
    b["boxes"] = F.pad(torch.from_numpy(np.load(STREET / f"{name}.boxes.npz")["poses"][:, given]).float().cuda(), (0, 0, 0, 0, 0, 0, 1, 0), value=torch.nan)
    laid_out(b)
    b["on_mover"] = (b["moves"] != torch.eye(4, device="cuda")).flatten(1).any(1)[b["labels"]] & (b["depth"] > 0)
    return b, poles_of(b)


def shift_to_metres(rest, b):
    valid = b["depth"] > 0
    return (rest[valid] - b["depth"][valid].log()).median()


def each_object(off, labels, valid):
    frames = torch.arange(len(labels), device=labels.device)[:, None, None] * (labels.max() + 1)
    return each_piece(off[valid].abs(), (labels + frames)[valid].unique(return_inverse=True)[1])


def each_piece(off, names):
    counts = torch.bincount(names).float()
    return (summed(off, names, len(counts)) / counts.clamp_min(1))[counts >= 20].mean()


# box: compared with the true depth, on the stickers themselves and pixel by pixel; a pixel counts, and a piece counts
def losses(rest, stickers, b):
    s, valid, shift = b["sheet"], b["depth"] > 0, shift_to_metres(rest, b)
    off = torch.where(valid, rest - shift - torch.where(valid, b["depth"], 1).log(), 0)
    apart = (stickers - shift - s["true"]).abs()
    return torch.stack([off[valid].abs().mean() + each_object(off, b["labels"], valid), apart[s["first"]].mean() + each_piece(apart[s["first"]], s["piece"][s["first"]]), 0.5 * (apart[~s["first"]].mean() + each_piece(apart[~s["first"]], s["piece"][~s["first"]]))])


# box: draw the stickers into a frame, the nearest surface wins
@torch.no_grad()
def composed(rest, log_depth, b, frames):
    s = b["sheet"]
    near = torch.zeros(s["shape"], device=rest.device)
    near[s["place"]] = (-log_depth).exp()
    home = (1 / near[0].clamp_min(1e-6))[:, int(WIDER * SHARPER * rest.shape[1]):, int(WIDER * SHARPER * rest.shape[2]):][:, :SHARPER * rest.shape[1], :SHARPER * rest.shape[2]]
    front = drawn(list(zip(near, s["kept"])), thickness(home, b["pieces"], b["owner"], s["focal"]), s["focal"], s["middle"], b["rays"], b["world_to_camera"], b["whose"], b["moves"], frames, SHARPER)
    empty = ~front.isfinite()
    return torch.where(empty, rest[frames], front.clamp_min(1e-3).log()), empty & (b["depth"][frames] > 0)


def scores(log_depth, b, poles):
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
    return {"bend m": np.median(bends), "worst tenth m": np.percentile(bends, 90), "place off %": 100 * np.median(placed), "step kept": np.median(kept), "melted %": 100 * np.mean(np.array(kept) < MELTED), "behind off %": 100 * np.median(behind),
            "in the air %": 100 * air[borders(b["depth"]) & valid].float().mean().item(), "all pixels %": 100 * off[valid].abs().mean().item(), "each object %": 100 * each_object(off, b["labels"], valid).item()}


def right(log_depth, b, poles):
    valid = b["depth"] > 0
    true = torch.where(b["depth"] > 0, b["depth"], 1).log()
    around = F.unfold(torch.where(b["depth"] > 0, b["depth"], 1e9)[:, None].log(), 3, padding=1).reshape(len(true), 9, *true.shape[1:])
    good = lambda off, where=valid: 100 * (off[where] < 0.05).float().mean().item()
    return {"within 5% %": good((log_depth - true).abs()), "on moving things %": good((log_depth - true).abs(), b["on_mover"]), "one pixel off allowed %": good((log_depth[:, None] - around).abs().amin(1))} | scores(log_depth, b, poles)


@torch.no_grad()
def look(model, clips, frames, path, true=False):
    rows, saved = {"stickers": [], "pixel by pixel": []}, {}
    for i, (b, poles) in enumerate(clips):
        rest, stickers = model(b)
        shift = shift_to_metres(rest, b)
        rest, stickers = rest - shift, b["sheet"]["true"] if true else stickers - shift
        log_depth, empty = composed(rest, stickers, b, frames)
        some = {k: b[k][frames] for k in ("depth", "labels", "on_mover")}
        rows["stickers"].append(right(log_depth, some, poles) | {"nothing drawn %": 100 * empty.float().mean().item()}); rows["pixel by pixel"].append(right(rest[frames], some, poles))
        saved |= {f"{k}{i}": v.cpu().numpy() for k, v in (("stickers", log_depth), ("rest", rest[frames]), ("true", some["depth"]), ("labels", some["labels"]), ("rays", b["rays"][frames]))}
    np.savez(path, **saved)
    return "".join(f"\n  {how}: " + ", ".join(f"{k} {np.mean([r[k] for r in each]):.2f}" for k in each[0]) for how, each in rows.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", default=sorted(f.name.split(".")[0] for f in STREET.glob("*.clip.npz")))
    p.add_argument("--steps", type=int, default=200); p.add_argument("--every", type=int, default=40); p.add_argument("--given", type=int, default=6); p.add_argument("--scored", type=int, nargs="+", default=[1, 4])
    p.add_argument("--lr", type=float, default=3e-5); p.add_argument("--new-lr", type=float, default=3e-4); p.add_argument("--seed", type=int, default=0); p.add_argument("--init", type=Path); p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed); args.out.mkdir(parents=True, exist_ok=True)
    given = np.linspace(0, 19, args.given).round().astype(int)
    clips = [loaded(name, given) for name in args.clips]
    print([b["sheet"]["count"] for b, _ in clips], "stickers,", [len(b["sheet"]["token_piece"]) for b, _ in clips], "tokens,", [len(b["sheet"]["note"]) for b, _ in clips], "notes", flush=True)
    model = OneShape().cuda()
    if args.init:
        print(model.load_state_dict(torch.load(args.init, map_location="cuda"), strict=False), flush=True)
    old, new = [[p for n, p in model.named_parameters() if n.startswith(BRAIN) == whether] for whether in (True, False)]
    optimiser = torch.optim.AdamW([{"params": old, "lr": args.lr}, {"params": new, "lr": args.new_lr}], weight_decay=0)
    print("true values in:", look(model, clips, args.scored, args.out / "true.npz", True), flush=True)
    print("step 0:", look(model, clips, args.scored, args.out / "step0.npz"), flush=True)
    warming = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda done: min(1, (done + 1) / WARMUP))
    began = time.time()
    for step in range(1, args.steps + 1):
        said = []
        for b, _ in clips:
            terms = losses(*model(b), b)
            (terms.sum() / len(clips)).backward(); said.append(terms.detach())
        nn.utils.clip_grad_norm_(old, 1.0); nn.utils.clip_grad_norm_(new, 1.0)
        optimiser.step(); warming.step(); optimiser.zero_grad()
        if step % 10 == 0 or step == 1:
            print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(("pixel by pixel", "stickers", "their unseen parts"), torch.stack(said).mean(0).tolist())) + f" ({(time.time() - began) / step:.1f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
        if step % args.every == 0:
            print(f"step {step}:", look(model, clips, args.scored, args.out / f"step{step}.npz"), flush=True)
            torch.save(model.state_dict(), args.out / "model.pt")


if __name__ == "__main__":
    main()
