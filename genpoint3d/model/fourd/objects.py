# box: one decoder (a slot per object, one more for the ground and walls; each says its shape and its place in every frame, looks at its drawing and fixes them)
import argparse
import importlib
import mmap
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.optimize import linear_sum_assignment
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from genpoint3d.model.fourd.data import MOVI, movi_clips
from genpoint3d.model.fourd.drawn import HALF, SEEN_CELLS, SHAPES, THICKER, Said, as_first_seen, degrees, depth_map, depth_scores, moves, own_unit, shape_losses, shape_scores
from genpoint3d.model.fourd.pi4_layers import BLOCKS, part, time_gates
from genpoint3d.model.fourd.scene import saved_scenes, surface_of

MOTION = importlib.import_module("pi4_parts.decoder")

QUERIES = 20
WIDTH = 256
FRAMES = 24
GRID = 24
MASK = 96
HEADER = 128
DRAWN_FRAMES = [0, 4, 8, 12, 16, 20]
FROZEN, LEARNING = (12, 13), (14, 15)
TOKENS = {False: ["pi4motion384", "pi4geometry384"], True: ["pi4mid384", "pi4late384"]}
WORKERS = 6
VAL = [f"f{i:06d}" for i in range(980, 1000)]


def sincos(n, width):
    angles = torch.arange(n)[:, None] / 10000 ** (torch.arange(width // 2)[None] * 2 / width)
    return torch.cat([angles.sin(), angles.cos()], 1)


class GeometryEnd(nn.Module):
    def __init__(self, weights):
        super().__init__()
        block = lambda name: self.loaded(weights, name)
        self.before = nn.ModuleList([block("frame_block"), block("global_block")]).requires_grad_(False)
        self.frame_block, self.global_block, self.readout = block("frame_block"), block("global_block"), block("readout")
        for name in ["frame_gates", "global_gates"]:
            self.register_buffer(name, torch.stack([time_gates(weights, f"geometry_decoder.{name}", step) for step in range(16)]))

    @staticmethod
    def loaded(weights, name):
        block = BLOCKS.Block(1024, 16, normalize=True, scaled=True)
        block.load_state_dict(part(weights, f"geometry_decoder.{name}."))
        return block

    def forward(self, features, positions):
        T, N, C = features.shape
        passed = lambda f, step, in_frame, in_clip: in_clip(in_frame(f.reshape(T, N, C), positions, gates=self.frame_gates[step]).reshape(1, T * N, C), gates=self.global_gates[step])
        features = features.float()
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                for step in FROZEN:
                    features = passed(features, step, *self.before)
            for step in LEARNING:
                features = checkpoint(passed, features, step, self.frame_block, self.global_block, use_reentrant=False)
            return self.readout(features.reshape(T, N, C), positions).float()


class LastPasses(nn.Module):
    def __init__(self, passes=2):
        super().__init__()
        self.passes = passes
        self.motion = MOTION.MotionDecoder()
        self.motion.load_state_dict(part(load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors")), "motion_decoder."))
        for steered in [self.motion.frame_condition, self.motion.global_condition, self.motion.frame_gates, self.motion.global_gates]:
            steered.requires_grad_(False)

    def forward(self, late, registers, geometry):
        B, T, N, C = late.shape
        geometry = torch.cat([registers, geometry.reshape(B, T, N - 5, C)], 2).float()
        positions = BLOCKS.patch_positions(B * T, GRID, GRID, late.device)
        by_frame, by_clip = geometry.reshape(B * T, N, C), geometry.reshape(B, T * N, C)
        features, motion = late.float(), self.motion
        with torch.autocast("cuda", torch.bfloat16):
            for index in range(8 - self.passes, 8):
                in_frames = lambda f, index=index: motion.frame_block(f.reshape(B * T, N, C), positions, gates=motion.frame_gates(index, B * T), modulation=motion.frame_condition(by_frame, index))
                in_clip = lambda f, index=index: motion.global_block(f.reshape(B, T * N, C), gates=motion.global_gates(index, B), modulation=motion.global_condition(by_clip, index))
                features = checkpoint(in_clip, checkpoint(in_frames, features, use_reentrant=False), use_reentrant=False)
            return motion.readout(features.reshape(B * T, N, C), positions).float()[:, 5:].reshape(B, T, GRID * GRID, C)


class Slots(nn.Module):
    def __init__(self, layers=4, heads=8, last_passes=False, rounds=1):
        super().__init__()
        self.last_passes, self.geometry = (LastPasses(), GeometryEnd(load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors")))) if last_passes else (None, None)
        self.rounds = rounds
        self.read, self.read_geometry = nn.Linear(1024, WIDTH), nn.Linear(1024, WIDTH, bias=False)
        self.frame, self.when = nn.Embedding(FRAMES, WIDTH), nn.Embedding(FRAMES, WIDTH)
        position = torch.cat([sincos(GRID, WIDTH // 2)[:, None].expand(GRID, GRID, -1), sincos(GRID, WIDTH // 2)[None].expand(GRID, GRID, -1)], -1)
        self.register_buffer("position", position.reshape(GRID * GRID, WIDTH))
        self.queries, self.still = nn.Embedding(QUERIES, WIDTH), nn.Embedding(1, WIDTH)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(WIDTH, heads, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers)
        self.is_object = nn.Linear(WIDTH, 1)
        self.says = Said(WIDTH)
        self.again, self.told = nn.Linear(WIDTH, WIDTH, bias=False), nn.Linear(WIDTH + 2, WIDTH, bias=False)
        for new in [self.again, self.told, self.read_geometry]:
            nn.init.zeros_(new.weight)
        self.pixels = nn.Sequential(nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2), nn.GELU(), nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2))
        self.mask_key = nn.Linear(WIDTH, WIDTH)

    def forward(self, *tokens):
        *tokens, rays = tokens
        motion, geometry = self.understood(*tokens) if self.last_passes else tokens
        B, T = motion.shape[:2]
        memory = self.read(motion.reshape(B, T, GRID * GRID, 1024).float()) + self.read_geometry(geometry.reshape(B, T, GRID * GRID, 1024).float()) + self.position + self.frame.weight[:, None]
        first = (torch.cat([self.queries.weight, self.still.weight])[:, None] + self.when.weight).expand(B, -1, -1, -1)
        slots, made = first, []
        for turn in range(self.rounds):
            if made:
                slots = first + self.again(slots)
                memory = memory + self.told(torch.stack([self.looked_back(*one) for one in zip(made[-1], rays)]))
            slots, masks = checkpoint(self.guess, slots, memory, use_reentrant=False)
            made.append([dict(slots=slot, masks=mask, is_object=self.is_object(slot[:-1].mean(1))[:, 0]) for slot, mask in zip(slots, masks)])
        return made

    def understood(self, mid, late):
        positions = BLOCKS.patch_positions(FRAMES, GRID, GRID, mid.device)
        geometry = torch.stack([self.geometry(one, positions) for one in mid])
        return self.last_passes(late, geometry[:, :, :5], geometry[:, :, 5:]), geometry[:, :, 5:]

    def guess(self, slots, memory):
        B, S, T = slots.shape[:3]
        with torch.autocast("cuda", torch.bfloat16):
            pixels = self.pixels(memory.reshape(B * T, GRID, GRID, WIDTH).permute(0, 3, 1, 2)).reshape(B, T, WIDTH, MASK, MASK)
            slots = slots.flatten(1, 2)
            for layer in self.decoder.layers:
                slots = slots + layer._sa_block(layer.norm1(slots), None, None)
                in_frame = slots.reshape(B, S, T, WIDTH).transpose(1, 2).flatten(0, 1)
                in_frame = in_frame + layer._mha_block(layer.norm2(in_frame), memory.flatten(0, 1), None, None)
                slots = in_frame.reshape(B, T, S, WIDTH).transpose(1, 2).flatten(1, 2)
                slots = slots + layer._ff_block(layer.norm3(slots))
        slots = slots.float().reshape(B, S, T, WIDTH)
        return slots, torch.einsum("bqtc,btchw->bqthw", self.mask_key(slots[:, :-1]), pixels.float()) / WIDTH ** 0.5

    def say(self, made, which):
        return self.says(made["slots"][:-1][which], made["slots"][-1])

    @torch.no_grad()
    def looked_back(self, made, rays):
        found, frames = made["is_object"] > 0, torch.arange(FRAMES, device=rays.device)
        nearest, owner = depth_map(self.say(made, found), F.adaptive_avg_pool2d(rays.permute(2, 0, 1), GRID).flatten(1).T, frames)
        hit = nearest.isfinite()
        far = torch.where(hit, nearest, 1.0).log()
        far = (far - far[hit].median()) * hit if hit.any() else far
        owners = torch.cat([made["slots"][:-1][found], made["slots"][-1:]])
        return torch.cat([owners[owner, frames[:, None]] * hit[..., None], far[..., None], hit[..., None].float()], -1)


def past_page_cache(path, kind):
    size = os.path.getsize(path)
    buffer = mmap.mmap(-1, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)
    file = os.open(path, os.O_RDONLY | os.O_DIRECT)
    assert os.readv(file, [buffer]) == size, path
    os.close(file)
    return torch.frombuffer(buffer, dtype=kind, count=(size - HEADER) // kind.itemsize, offset=HEADER)


def tokens_past_page_cache(path):
    return past_page_cache(path, torch.float16).reshape(FRAMES, -1, 1024)


class Clips(torch.utils.data.Dataset):
    def __init__(self, names, last_passes=False):
        self.names, self.kinds = names, TOKENS[last_passes]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        labels = past_page_cache(MOVI / f"{name}.labels384.npy", torch.uint8).reshape(FRAMES, 4 * MASK, 4 * MASK)[:, 2::4, 2::4].clone()
        extrinsics = np.load(MOVI / f"{name}.camera.npz")["extrinsics"].astype(np.float64)
        poses = np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
        surface = np.load(MOVI / f"{name}.surface.npy").astype(np.float64)
        bodies = [k for k in range(len(poses)) if (labels == k + 1).any()]
        first = extrinsics[0] @ poses[bodies, :1]
        moved = extrinsics[0] @ poses[bodies] @ np.linalg.inv(poses[bodies, :1]) @ np.linalg.inv(extrinsics[0])
        points = torch.from_numpy(np.einsum("kij,knj->kni", first[:, 0, :3, :3], surface[bodies]) + first[:, 0, None, :3, 3]).float()
        truth = dict(labels=labels, bodies=torch.tensor(bodies), points=points,
                     rotations=torch.from_numpy(moved[..., :3, :3]).float(), shifts=torch.from_numpy(moved[..., :3, 3]).float(),
                     camera=torch.from_numpy(extrinsics @ np.linalg.inv(extrinsics[0])).float(), size=(points.amax(1) - points.amin(1)).norm(dim=-1))
        truth |= true_places(name, bodies, surface[bodies], extrinsics[None] @ poses[bodies], truth["labels"][None] == truth["bodies"][:, None, None, None] + 1)
        return [tokens_past_page_cache(MOVI / f"{name}.{kind}.npy") for kind in self.kinds] + [truth["rays"]], truth


def true_places(name, bodies, surface, in_camera, masks):
    depth = past_page_cache(MOVI / f"{name}.depth384.npy", torch.float32).reshape(FRAMES, 4 * MASK, 4 * MASK)[:, 2::4, 2::4]
    pi4_depth = past_page_cache(MOVI / f"{name}.pi4rough384.npy", torch.float16).reshape(FRAMES, MASK, MASK, 3)[..., 2].float().exp()
    camera, meshes = np.load(MOVI / f"{name}.camera.npz"), np.load(MOVI / f"{name}.meshes.npz")
    K, width = torch.from_numpy(camera["intrinsics"]).float(), float(camera["hw"][0])
    shapes = [np.load(SHAPES / f"{meshes['asset'][b]}.npz") for b in bodies]
    turn, scale = meshes["turn"][bodies], meshes["scale"][bodies]
    middle = np.einsum("kij,kj->ki", turn, np.stack([shape["centre"] for shape in shapes])) * scale[:, None]
    points = torch.from_numpy(np.einsum("ktij,knj->ktni", in_camera[..., :3, :3], surface) + in_camera[:, :, None, :3, 3]).float()
    pixels = torch.einsum("tij,ktnj->ktni", K, points)
    pixels = pixels[..., :2] / pixels[..., 2:].clamp_min(1e-3) * MASK / width
    box = (pixels.amax(2) - pixels.amin(2)).clamp_min(1).prod(-1)
    whole = ((pixels > 0) & (pixels < MASK)).all(-1).all(-1)
    extent = lambda line: (MASK - line.argmax(-1) - line.flip(-1).argmax(-1)) * line.any(-1)
    line = (torch.arange(MASK) + 0.625) * width / MASK
    return dict(rays=torch.stack([((line - K[0, 0, 2]) / K[0, 0, 0]).expand(MASK, MASK), ((line - K[0, 1, 2]) / K[0, 1, 1])[:, None].expand(MASK, MASK)], -1),
                depth=depth.clone(), pi4_depth=pi4_depth,
                shapes=torch.from_numpy(np.stack([shape["field"] for shape in shapes])).float() - THICKER,
                turns=torch.from_numpy(in_camera[..., :3, :3] @ turn[:, None]).float(),
                centres=torch.from_numpy(np.einsum("ktij,kj->kti", in_camera[..., :3, :3], middle) + in_camera[..., :3, 3]).float(),
                diameters=torch.tensor([float(shape["diameter"]) * k for shape, k in zip(shapes, scale)]).float(),
                clear=whole & (extent(masks.any(2).float()) * extent(masks.any(3).float()) > 0.8 * box), seen=masks.any(-1).any(-1))


def stacked(items):
    return [torch.stack(kind) for kind in zip(*(tokens for tokens, _ in items))], [truth for _, truth in items]


def loader(clips, batch, workers=1, **options):
    return torch.utils.data.DataLoader(clips, batch, collate_fn=stacked, num_workers=workers, pin_memory=True, persistent_workers=True, **options)


def moved(points, rotations, shifts):
    return torch.einsum("ktij,knj->ktni", rotations, points) + shifts[:, :, None]


def mask_costs(masks, wanted):
    logits, wanted = masks.flatten(1), wanted.flatten(1)
    positive = F.softplus(-logits) @ wanted.T
    negative = F.softplus(logits) @ (1 - wanted).T
    probability = logits.sigmoid()
    dice = 1 - (2 * probability @ wanted.T + 1) / (probability.sum(1, keepdim=True) + wanted.sum(1)[None] + 1)
    return (positive + negative) / logits.shape[1] + dice


def matched(is_object, masks, wanted):
    with torch.no_grad():
        cost = mask_costs(masks, wanted) - is_object.sigmoid()[:, None]
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(rows, device=masks.device), torch.as_tensor(columns, device=masks.device)


def overlap(made, true):
    return ((made & true).sum((1, 2, 3)) / (made | true).sum((1, 2, 3)).clamp_min(1)).mean()


def errors(model, truth, made):
    truth = as_first_seen({k: v.cuda(non_blocking=True) for k, v in truth.items()})
    masks, is_object = made["masks"], made["is_object"]
    true_masks = truth["labels"][None] == truth["bodies"][:, None, None, None] + 1
    rows, columns = matched(is_object, masks, true_masks.float())
    wanted = torch.zeros_like(is_object); wanted[rows] = 1
    said = model.say(made, rows)
    unit = own_unit(said, truth, columns)
    losses = {"class": F.binary_cross_entropy_with_logits(is_object, wanted),
              "mask": mask_costs(masks[rows], true_masks[columns].float()).diagonal().mean(),
              **shape_losses(said, truth, columns, unit)}
    if model.training:
        return losses
    turns, shifts = moves(said)
    off = moved(truth["points"][columns] / unit, turns, shifts) * unit - moved(truth["points"][columns], truth["rotations"][columns], truth["shifts"][columns])
    some, found = torch.tensor(DRAWN_FRAMES, device=masks.device), torch.where(is_object > 0)[0]
    maps, owner = depth_map(model.say(made, found), truth["rays"].flatten(0, 1), some)
    owner = torch.cat([found, found.new_tensor([-1])])[owner].masked_fill(maps.isinf(), -1).reshape(len(some), MASK, MASK)
    return {"outline IoU": overlap(owner[None] == rows[:, None, None, None], true_masks[columns][:, some]), "mask IoU": overlap(masks[rows] > 0, true_masks[columns]),
            "move": (off.norm(dim=-1).mean((1, 2)) / truth["size"][columns]).mean(), **turn_scores(turns, truth["rotations"][columns], true_masks[columns].sum((-1, -2))),
            "camera": losses["camera"] / 3, **shape_scores(said, truth, columns, unit), **depth_scores(maps, truth, some)}


def turn_scores(made, true, cells):
    both = (cells[:, :1] >= SEEN_CELLS) & (cells >= SEEN_CELLS)
    angle, error = degrees(torch.eye(3, device=made.device).expand_as(true), true), degrees(made, true)
    large = both & (angle > 30)
    return {"turn deg over 30": error[large].mean(), "never turning over 30": angle[large].mean()} if large.any() else {}


def measured(model, clips, errors):
    model.eval()
    rows = []
    with torch.no_grad():
        for tokens, truths in clips:
            rows += [errors(model, truth, made) for made, truth in zip(model(*[t.cuda(non_blocking=True) for t in tokens])[-1], truths)]
    model.train()
    return {k: float(np.nanmean([r[k].item() for r in rows if k in r])) for k in {k: 0 for r in rows for k in r}}


def shown(scores):
    return ", ".join(f"{k} {v:.3f}" if v < 1 else f"{k} {v:.1f}" for k, v in scores.items())


BRAIN = ("last_passes.", "geometry.")
MARKS = {"outline IoU": 1, "move": -1, "turn deg over 30": -1, "drawn distance % clear": -1, "drawn distance % part hidden": -1}


def ready(kinds, count):
    return [n for n in movi_clips() if all((MOVI / f"{n}.{kind}.npy").exists() for kind in kinds) and n not in VAL][:count]


def train(args, model, clips_of, errors, names, marks, brain):
    names = args.clips or names
    val_names = args.clips or VAL
    print(len(names), "train clips,", len(val_names), "val clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ours = [p for n, p in model.named_parameters() if not n.startswith(brain) and p.requires_grad]
    pi4 = [p for n, p in model.named_parameters() if n.startswith(brain) and p.requires_grad]
    groups, rates = [{"params": ours}], [args.lr]
    if pi4:
        groups.append({"params": pi4}); rates.append(args.pi4_lr)
    optimiser = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rates, total_steps=args.steps, pct_start=0.05)
    draws = list(torch.utils.data.RandomSampler(names, replacement=True, num_samples=args.steps * args.batch * args.batches_a_step, generator=torch.Generator().manual_seed(0)))
    val, same = [loader(clips_of(some), args.batch) for some in (val_names, names[:len(val_names)])]
    recent, best, stale, done, kept = [], {}, 0, 0, args.out / "last.pt"
    if kept.exists():
        saved = torch.load(kept)
        model.load_state_dict(saved["model"]); optimiser.load_state_dict(saved["optimiser"]); schedule.load_state_dict(saved["schedule"])
        best, stale, done = saved["best"], saved["stale"], saved["done"]
        print("going on from step", done // args.batches_a_step, flush=True)
    else:
        print(f"step 0 val: {shown(measured(model, val, errors))}", flush=True)
    clips = loader(clips_of(names, True), args.batch, WORKERS, sampler=draws[done * args.batch:])
    started = time.time()
    for batch, (tokens, truths) in enumerate(clips, done + 1):
        torch.manual_seed(batch)
        made = model(*[t.cuda(non_blocking=True) for t in tokens])
        by_round = [[errors(model, truth, one) for one, truth in zip(guess, truths)] for guess in made]
        total = sum(v for guess in by_round for one in guess for v in one.values())
        (total / len(made) / len(truths) / args.batches_a_step).backward()
        recent += [{k: v.detach() for k, v in one.items()} for one in by_round[-1]]
        if batch % args.batches_a_step:
            continue
        for group in groups:
            nn.utils.clip_grad_norm_(group["params"], 1.0)
        optimiser.step(); optimiser.zero_grad(); schedule.step()
        step = batch // args.batches_a_step
        if step % args.every:
            continue
        losses = {k: torch.stack([one[k] for one in recent]).mean().item() for k in recent[0]}; recent = []
        assert np.isfinite(list(losses.values())).all(), losses
        seconds = (time.time() - started) / args.every
        scores = measured(model, val, errors)
        print(f"step {step} loss: {shown(losses)} ({seconds:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)\n  val: {shown(scores)}\n  train: {shown(measured(model, same, errors))}", flush=True)
        better = [k for k, sign in marks.items() if k in scores and sign * scores[k] > sign * best.get(k, -sign * np.inf)]
        best |= {k: scores[k] for k in better}
        stale = 0 if better else stale + 1
        torch.save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(), schedule=schedule.state_dict(), best=best, stale=stale, done=batch), kept.with_suffix(".new"))
        os.replace(kept.with_suffix(".new"), kept)
        if "outline IoU" in better:
            torch.save(model.state_dict(), args.out / "objects.pt")
        if stale == 8:
            print("stopped: nothing on val better for eight vals", flush=True)
            break
        started = time.time()


@torch.no_grad()
def scene(model, made, rays):
    found, frames = torch.where(made["is_object"] > 0)[0], torch.arange(FRAMES, device=rays.device)
    said = model.say(made, found)
    maps, owner = depth_map(said, rays.flatten(0, 1), frames)
    owner = owner.masked_fill(maps.isinf() | (owner == len(found)), -1)
    places = torch.zeros(len(found) + 1, FRAMES, 4, 4, device=rays.device); places[..., 3, 3] = 1
    places[..., :3, :3], places[..., :3, 3] = said["turns"], said["centres"]
    camera = places[-1] @ torch.linalg.inv(places[-1, 0])
    places[..., :3, :3] *= said["log_size"].exp()[:, None, None, None]
    meshes = [surface_of(-field.cpu().numpy(), np.full(3, -HALF), 2 * HALF) for field in said["fields"][:-1]]
    return dict(depth=maps.reshape(FRAMES, MASK, MASK), owner=owner.reshape(FRAMES, MASK, MASK), camera=camera, to_camera=places[:-1], meshes={"drawn": meshes})


def from_sixteen(path, model):
    weights = torch.load(path)
    return weights | {"queries.weight": torch.cat([weights["queries.weight"], model.queries.weight.detach()[len(weights["queries.weight"]):]])}


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, help="no training: write what the weights in --out/objects.pt answer for each clip here, for scene.py to score")
    p.add_argument("--clips", nargs="*")
    p.add_argument("--train-clips", type=int, help="only the first so many")
    p.add_argument("--pi4-lr", type=float, default=1e-4)
    p.add_argument("--init", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batches-a-step", type=int, default=1)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    return p


def main():
    p = options()
    p.add_argument("--last-passes", action="store_true", help="the last two passes and the readout of both of Pi4's decoders learn too")
    p.add_argument("--rounds", type=int, default=1, help="the slots look at their own drawing beside the tokens and guess again, same weights")
    args = p.parse_args()
    model = Slots(last_passes=args.last_passes, rounds=args.rounds).cuda()
    if args.init:
        lacking = model.load_state_dict({k: v for k, v in from_sixteen(args.init, model).items() if not k.startswith("move.")}, strict=False)
        assert not lacking.unexpected_keys and all(k.startswith((*BRAIN, "read_geometry.", "still.", "when.", "says.", "again.", "told.")) for k in lacking.missing_keys), lacking
        if "when.weight" in lacking.missing_keys:
            model.when.load_state_dict(model.frame.state_dict())
    if args.scenes:
        return saved_scenes(args, model, lambda names: Clips(names, args.last_passes), scene)
    train(args, model, lambda names, learning=False: Clips(names, args.last_passes), errors, ready(TOKENS[args.last_passes] + ["pi4rough384"], args.train_clips), MARKS, BRAIN)


if __name__ == "__main__":
    main()
