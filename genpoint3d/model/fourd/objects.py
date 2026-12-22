# box: Pi4 extended, the object decoder (which object every pixel is, and each object's move per frame)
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
from scipy.optimize import linear_sum_assignment
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.models import ResNet50_Weights, resnet50
from genpoint3d.model.fourd.data import MOVI, movi_clips
from genpoint3d.model.fourd.pi4_layers import BLOCKS, part

MOTION = importlib.import_module("pi4_parts.decoder")

QUERIES = 16
WIDTH = 256
FRAMES = 24
GRID = 24
MASK = 96
HEADER = 128
LOOK = 1.2
TURN_TOKENS = 64
TURN_FRAMES = 6
SEEN_CELLS = 8
TOKENS = {False: ["pi4motion384"], True: ["pi4late384", "pi4registers384", "pi4geometry384"]}
WORKERS = 6
VAL = [f"f{i:06d}" for i in range(980, 1000)]


def sincos(n, width):
    angles = torch.arange(n)[:, None] / 10000 ** (torch.arange(width // 2)[None] * 2 / width)
    return torch.cat([angles.sin(), angles.cos()], 1)


def rotation_from_6d(six):
    a, b = F.normalize(six[..., :3], dim=-1), six[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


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
                features = motion.frame_block(features.reshape(B * T, N, C), positions, gates=motion.frame_gates(index, B * T), modulation=motion.frame_condition(by_frame, index))
                features = motion.global_block(features.reshape(B, T * N, C), gates=motion.global_gates(index, B), modulation=motion.global_condition(by_clip, index))
            return motion.readout(features.reshape(B * T, N, C), positions).float()[:, 5:].reshape(B, T, GRID * GRID, C)


class Place(nn.Module):
    def __init__(self):
        super().__init__()
        self.rough = nn.Linear(3, WIDTH)
        self.size = nn.Sequential(nn.Linear(2 * WIDTH + 5, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2))
        self.frame = nn.Sequential(nn.Linear(2 * WIDTH + 5, WIDTH), nn.GELU(), nn.Linear(WIDTH, 3))
        for last in [self.rough, self.size[-1], self.frame[-1]]:
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def seen(self, rough):
        small = F.adaptive_avg_pool2d(rough.flatten(0, 1).permute(0, 3, 1, 2), GRID).permute(0, 2, 3, 1).reshape(*rough.shape[:2], GRID * GRID, 3)
        return self.rough(torch.cat([small[..., :2], small[..., 2:] - rough[..., 2].flatten(1).median(1).values[:, None, None, None]], -1))

    def forward(self, queries, looked, masks, rough):
        inside = masks.detach().sigmoid() * (masks.detach() > 0) + 1e-6
        area = inside.sum((-1, -2))
        mean = torch.einsum("bqthw,bthwc->bqtc", inside, rough) / area[..., None]
        spread = torch.einsum("bqthw,bthwc->bqtc", inside, rough[..., :2].square()) / area[..., None] - mean[..., :2].square()
        look = 0.5 * spread.sum(-1).clamp_min(1e-5).log()
        level = rough[..., 2].flatten(1).median(1).values[:, None, None]
        measured = torch.cat([mean[..., :2], mean[..., 2:] - level[..., None], look[..., None], (area + 1).log()[..., None] / 5], -1)
        known = torch.cat([queries[:, :, None].expand_as(looked), looked, measured], -1)
        trust, scale = self.size(known).unbind(-1)
        trust = (trust + (area + 1).log()).softmax(-1)
        log_size = (trust * (mean[..., 2] + look + LOOK + scale)).sum(-1)
        frame = self.frame(known)
        return log_size, frame[..., 0] - look - LOOK, mean[..., :2] + look.exp()[..., None] * frame[..., 1:]


class Fine(nn.Module):
    def __init__(self, narrow=128):
        super().__init__()
        image = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.quarter = nn.Sequential(image.conv1, image.bn1, image.relu, image.maxpool, image.layer1).requires_grad_(False)
        self.eighth = image.layer2.requires_grad_(False)
        self.top, self.from_eighth, self.from_quarter = nn.Conv2d(WIDTH, narrow, 1), nn.Conv2d(512, narrow, 1), nn.Conv2d(256, narrow, 1)
        self.at_eighth, self.at_quarter = [nn.Sequential(nn.Conv2d(narrow, narrow, 3, padding=1), nn.GroupNorm(32, narrow), nn.ReLU()) for _ in range(2)]
        self.last = nn.Conv2d(narrow, WIDTH, 3, padding=1)
        nn.init.zeros_(self.last.weight); nn.init.zeros_(self.last.bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None] * 255)
        self.register_buffer("deviation", torch.tensor([0.229, 0.224, 0.225])[:, None, None] * 255)

    def train(self, mode=True):
        super().train(mode)
        self.quarter.eval(); self.eighth.eval()
        return self

    def forward(self, coarse, frames):
        with torch.no_grad():
            quarter = self.quarter((frames.permute(0, 3, 1, 2).float() - self.mean) / self.deviation)
            eighth = self.eighth(quarter)
        up = self.at_eighth(F.interpolate(self.top(coarse), scale_factor=2.0) + self.from_eighth(eighth))
        return self.last(self.at_quarter(F.interpolate(up, scale_factor=2.0) + self.from_quarter(quarter)))


class Turn(nn.Module):
    def __init__(self, width=384, layers=4, heads=6):
        super().__init__()
        self.read = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.share = nn.Linear(1, width)
        self.when = nn.Parameter(torch.randn(2, 1, width) * 0.02)
        self.ask = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.row, self.column = nn.Embedding(GRID, width), nn.Embedding(GRID, width)
        self.whole = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, width))
        self.compare = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1, activation="gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 6))

    def forward(self, tokens, masks, frames):
        shares = F.avg_pool2d((masks.detach() > 0).float(), MASK // GRID).flatten(2)
        ends = torch.stack([torch.zeros_like(frames), frames], 1)
        share, where = shares[:, ends].topk(TURN_TOKENS, dim=-1)
        told = self.read(tokens[ends[None, ..., None], where]) + self.share(share[..., None]) + self.row(where // GRID) + self.column(where % GRID) + self.when
        asked = self.ask + self.whole(tokens.mean(1)[ends].flatten(1))[None, :, None].expand(len(masks), -1, -1, -1)
        told = torch.cat([asked, told.flatten(2, 3)], 2).flatten(0, 1)
        empty = F.pad(share.flatten(2) == 0, (1, 0)).flatten(0, 1)
        with torch.autocast("cuda", torch.bfloat16):
            told = self.compare(told, src_key_padding_mask=empty)[:, 0]
        return rotation_from_6d(self.answer(told.float())).reshape(len(masks), len(frames), 3, 3)


class Objects(nn.Module):
    def __init__(self, layers=4, heads=8, look_in_mask=False, last_passes=False, place=False, fine=False, turn=False):
        super().__init__()
        self.last_passes = LastPasses() if last_passes else None
        self.heads, self.look_in_mask = heads, look_in_mask
        self.norm = nn.LayerNorm(WIDTH) if look_in_mask else nn.Identity()
        self.read = nn.Linear(1024, WIDTH)
        self.frame = nn.Embedding(FRAMES, WIDTH)
        position = torch.cat([sincos(GRID, WIDTH // 2)[:, None].expand(GRID, GRID, -1), sincos(GRID, WIDTH // 2)[None].expand(GRID, GRID, -1)], -1)
        self.register_buffer("position", position.reshape(GRID * GRID, WIDTH))
        self.queries = nn.Embedding(QUERIES, WIDTH)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(WIDTH, heads, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers)
        self.pixels = nn.Sequential(nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2), nn.GELU(), nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2))
        self.is_object = nn.Linear(WIDTH, 1)
        self.mask_key = nn.Linear(WIDTH, WIDTH)
        self.move = nn.Sequential(nn.Linear(3 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 9))
        nn.init.zeros_(self.move[-1].weight)
        with torch.no_grad():
            self.move[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 0]))
        self.place = Place() if place else None
        self.fine = Fine() if fine else None
        self.turn = Turn() if turn else None

    def forward(self, *tokens):
        *tokens, frames = tokens if self.fine else (*tokens, None)
        *tokens, rough = tokens if self.place else (*tokens, None)
        tokens = self.last_passes(*tokens) if self.last_passes else tokens[0]
        B, T = tokens.shape[:2]
        memory = self.read(tokens.reshape(B, T, GRID * GRID, 1024).float()) + self.position + self.frame.weight[:T, None]
        if self.place:
            rough = rough.reshape(B, T, MASK, MASK, 3).float()
            memory = memory + self.place.seen(rough)
        with torch.autocast("cuda", torch.bfloat16):
            coarse = memory.reshape(B * T, GRID, GRID, WIDTH).permute(0, 3, 1, 2)
            pixels = self.pixels(coarse)
            if self.fine:
                pixels = pixels + self.fine(coarse, frames.flatten(0, 1))
            pixels = pixels.reshape(B, T, WIDTH, MASK, MASK).float()
        queries = self.queries.weight.expand(B, -1, -1)
        made = [self.answers(queries, memory, pixels, rough)] if self.look_in_mask else []
        for layer in self.decoder.layers:
            outside = self.outside(made[-1][1]) if self.look_in_mask else None
            with torch.autocast("cuda", torch.bfloat16):
                queries = layer(queries, memory.flatten(1, 2), memory_mask=outside).float()
            if self.look_in_mask:
                made.append(self.answers(queries, memory, pixels, rough))
        made = made or [self.answers(queries, memory, pixels, rough)]
        return [(*layer, tokens.reshape(B, T, GRID * GRID, 1024).float()) for layer in made] if self.turn else made

    def outside(self, masks):
        away = F.adaptive_avg_pool2d(masks.detach().flatten(0, 1), GRID).reshape(len(masks), QUERIES, -1) < 0
        away = away & ~away.all(-1, keepdim=True)
        return away.repeat_interleave(self.heads, 0)

    def answers(self, queries, memory, pixels, rough):
        queries = self.norm(queries)
        T = memory.shape[1]
        masks = torch.einsum("bqc,btchw->bqthw", self.mask_key(queries), pixels) / WIDTH ** 0.5
        small = F.adaptive_avg_pool2d(masks.flatten(0, 1), GRID).sigmoid().reshape(len(queries), QUERIES, T, GRID * GRID)
        looked = torch.einsum("bqtn,btnc->bqtc", small, memory) / small.sum(-1, keepdim=True).clamp_min(1e-3)
        six_shift = self.move(torch.cat([queries[:, :, None].expand(-1, -1, T, -1), looked, looked - looked[:, :, :1]], -1))
        made = self.is_object(queries)[..., 0], masks, rotation_from_6d(six_shift[..., :6]), six_shift[..., 6:]
        return made + self.place(queries, looked, masks, rough) if self.place else made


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
    def __init__(self, names, last_passes=False, place=False, fine=False):
        self.names, self.kinds, self.place, self.fine = names, TOKENS[last_passes] + ["pi4rough384"] * place, place, fine

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        labels = np.load(MOVI / f"{name}.labels.npy")
        extrinsics = np.load(MOVI / f"{name}.camera.npz")["extrinsics"].astype(np.float64)
        poses = np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
        surface = np.load(MOVI / f"{name}.surface.npy").astype(np.float64)
        bodies = [k for k in range(len(poses)) if (labels == k + 1).any()]
        first = extrinsics[0] @ poses[bodies, :1]
        moves = extrinsics[0] @ poses[bodies] @ np.linalg.inv(poses[bodies, :1]) @ np.linalg.inv(extrinsics[0])
        points = torch.from_numpy(np.einsum("kij,knj->kni", first[:, 0, :3, :3], surface[bodies]) + first[:, 0, None, :3, 3]).float()
        truth = dict(labels=torch.from_numpy(labels), bodies=torch.tensor(bodies), points=points,
                     rotations=torch.from_numpy(moves[..., :3, :3]).float(), shifts=torch.from_numpy(moves[..., :3, 3]).float(),
                     size=(points.amax(1) - points.amin(1)).norm(dim=-1))
        tokens = [tokens_past_page_cache(MOVI / f"{name}.{kind}.npy") for kind in self.kinds]
        if self.place:
            truth |= true_places(name, surface[bodies], extrinsics[None] @ poses[bodies], truth["labels"][None] == truth["bodies"][:, None, None, None] + 1, tokens[-1])
        if self.fine:
            tokens.append(past_page_cache(MOVI / f"{name}.npy", torch.uint8).reshape(FRAMES, 4 * MASK, 4 * MASK, 3))
        return tokens, truth


def true_places(name, surface, in_camera, masks, rough):
    depth = past_page_cache(MOVI / f"{name}.depth384.npy", torch.float32).reshape(FRAMES, 4 * MASK, 4 * MASK)[:, 2::4, 2::4]
    rough_depth = rough.reshape(FRAMES, MASK, MASK, 3)[..., 2].float().exp()
    scale = (depth / rough_depth)[depth > 0].median()
    camera = np.load(MOVI / f"{name}.camera.npz")
    points = torch.from_numpy(np.einsum("ktij,knj->ktni", in_camera[..., :3, :3], surface) + in_camera[:, :, None, :3, 3]).float()
    diameters = torch.stack([torch.cdist(p, p).max() for p in torch.from_numpy(surface[:, ::4]).float()])
    pixels = torch.einsum("tij,ktnj->ktni", torch.from_numpy(camera["intrinsics"]).float(), points)
    pixels = pixels[..., :2] / pixels[..., 2:].clamp_min(1e-3) * MASK / float(camera["hw"][0])
    box = (pixels.amax(2) - pixels.amin(2)).clamp_min(1).prod(-1)
    whole = ((pixels > 0) & (pixels < MASK)).all(-1).all(-1)
    extent = lambda line: (MASK - line.argmax(-1) - line.flip(-1).argmax(-1)) * line.any(-1)
    clear = whole & (extent(masks.any(2).float()) * extent(masks.any(3).float()) > 0.8 * box)
    log_ratio = (rough_depth * scale / depth.clamp_min(1e-3)).log()
    own = torch.stack([torch.stack([log_ratio[t][m[t] & (depth[t] > 0)].nanmedian() for t in range(FRAMES)]) for m in masks])
    return dict(centres=points.mean(2), diameters=diameters, scale=scale, clear=clear, seen=masks.any(-1).any(-1), pi4_distance=own)


def stacked(items):
    return [torch.stack(kind) for kind in zip(*(tokens for tokens, _ in items))], [truth for _, truth in items]


def loader(names, batch, last_passes=False, place=False, fine=False, **options):
    return torch.utils.data.DataLoader(Clips(names, last_passes, place, fine), batch, collate_fn=stacked, num_workers=WORKERS, pin_memory=True, persistent_workers=True, **options)


def moved(points, rotations, shifts):
    return torch.einsum("ktij,knj->ktni", rotations, points) + shifts[:, :, None]


def degrees(made, true):
    cosine = ((made.transpose(-1, -2) @ true).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(cosine.detach().clamp(-1, 1).acos())


def looks(masks):
    steps = (torch.arange(MASK, device=masks.device) + 0.5) / MASK
    area = masks.sum((-1, -2)).clamp_min(1)
    spread = sum((line * steps ** 2).sum(-1) / area - ((line * steps).sum(-1) / area) ** 2 for line in (masks.sum(-1), masks.sum(-2)))
    return 0.5 * (spread + 1 / 6 / MASK ** 2).log()


def looks_error(made, true):
    cells = true.sum((-1, -2))
    error = 100 * (looks(made.float()) - looks(true.float())).abs()
    seen = (cells > 0) & made.any(-1).any(-1)
    groups = {"looks % under 100": cells < 100, "looks % 100-300": (cells >= 100) & (cells < 300), "looks % over 300": cells >= 300}
    return {name: error[seen & group].mean() for name, group in groups.items() if (seen & group).any()}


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


def errors(model, truth, is_object, masks, rotations, shifts, *more):
    *place, tokens = more if model.turn else (*more, None)
    truth = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
    true_masks = (truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).float()
    rows, columns = matched(is_object, masks, true_masks)
    wanted = torch.zeros_like(is_object); wanted[rows] = 1
    target = moved(truth["points"][columns], truth["rotations"][columns], truth["shifts"][columns])
    made = moved(truth["points"][columns], rotations[rows], shifts[rows])
    turns = rotations[rows], truth["rotations"][columns]
    seen, true = masks[rows] > 0, true_masks[columns] > 0
    losses = {"class": F.binary_cross_entropy_with_logits(is_object, wanted),
              "mask": mask_costs(masks[rows], true_masks[columns]).diagonal().mean(),
              "move": ((made - target).norm(dim=-1).mean((1, 2)) / truth["size"][columns]).mean(),
              "turn": (turns[0] - turns[1]).square().sum((-1, -2)).mean()}
    scores = {"IoU": ((seen & true).sum((1, 2, 3)) / (seen | true).sum((1, 2, 3)).clamp_min(1)).mean(), "move": losses["move"], "turn deg": degrees(*turns).mean(), **looks_error(seen, true)}
    if model.turn:
        frames = torch.randperm(FRAMES - 1, device=masks.device)[:TURN_FRAMES] + 1 if model.training else torch.arange(1, FRAMES, device=masks.device)
        read_losses, read_scores = turns_read(model.turn(tokens, masks[rows], frames), truth["rotations"][columns][:, frames], true_masks[columns].sum((-1, -2)), frames)
        losses |= read_losses; scores |= read_scores
    if place:
        placed_losses, placed_scores = placed(truth, columns, *[p[rows] for p in place])
        losses |= placed_losses; scores |= placed_scores
    return losses, scores


def turns_read(made, true, cells, frames):
    both = (cells[:, :1] >= SEEN_CELLS) & (cells[:, frames] >= SEEN_CELLS)
    still = torch.eye(3, device=made.device).expand_as(true)
    angle, error = degrees(still, true), degrees(made, true)
    counts = both * torch.where(angle < 10, 0.1, 1.0)
    losses = {"turn": ((made - true).square().sum((-1, -2)) * counts).sum() / counts.sum().clamp_min(1)}
    scores = {f"turn deg {name}": error[both & group].mean() for name, group in {"under 5": angle < 5, "over 30": angle > 30}.items() if (both & group).any()}
    if (both & (angle > 30)).any():
        scores["never turning over 30"] = angle[both & (angle > 30)].mean()
    return losses, scores


def placed(truth, columns, log_size, log_ratio, rays):
    centres, diameters = truth["centres"][columns], truth["diameters"][columns]
    ahead = centres[..., 2] > 0.5
    distance = centres[..., 2].clamp_min(0.5)
    ratio_error = log_ratio - (distance / diameters[:, None]).log()
    size_error = log_size - (diameters / truth["scale"]).log()
    centre_error = (rays - centres[..., :2] / distance[..., None]).norm(dim=-1) * distance / diameters[:, None]
    distance_error = (log_size[:, None] + log_ratio - (distance / truth["scale"]).log()).abs()
    losses = {"size": size_error.abs().mean(), "ratio": ratio_error.abs()[ahead].mean(), "centre": centre_error[ahead].clamp(max=5).mean()}
    scores = {"size %": 100 * losses["size"], "centre": losses["centre"]}
    seen, clear, own = truth["seen"][columns] & ahead, truth["clear"][columns], truth["pi4_distance"][columns].abs()
    for name, frames in {"clear": seen & clear, "part hidden": seen & ~clear, "unseen": ahead & ~seen}.items():
        if frames.any():
            scores[f"distance % {name}"] = 100 * distance_error[frames].mean()
            if name != "unseen":
                scores[f"Pi4 % {name}"] = 100 * own[frames].nanmean()
    return losses, scores


def measured(model, clips):
    model.eval()
    rows = []
    with torch.no_grad():
        for tokens, truths in clips:
            rows += [errors(model, truth, *made)[1] for *made, truth in zip(*model(*[t.cuda(non_blocking=True) for t in tokens])[-1], truths)]
    model.train()
    return {k: float(np.nanmean([r[k].item() for r in rows if k in r])) for k in {k: 0 for r in rows for k in r}}


def shown(scores):
    return ", ".join(f"{k} {v:.3f}" if v < 1 else f"{k} {v:.1f}" for k, v in scores.items())


def train(args):
    names = args.clips or [n for n in movi_clips() if all((MOVI / f"{n}.{kind}.npy").exists() for kind in TOKENS[args.last_passes] + ["pi4rough384"] * args.place) and n not in VAL][:args.train_clips]
    val_names = args.clips or VAL
    print(len(names), "train clips,", len(val_names), "val clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model = Objects(look_in_mask=args.look_in_mask, last_passes=args.last_passes, place=args.place, fine=args.fine, turn=args.turn).cuda()
    if args.init:
        lacking = model.load_state_dict(torch.load(args.init), strict=False)
        assert not lacking.unexpected_keys and all(k.startswith(("last_passes.", "place.", "fine.", "turn.")) for k in lacking.missing_keys), lacking
    ours = [p for n, p in model.named_parameters() if not n.startswith("last_passes.") and p.requires_grad]
    pi4 = [p for n, p in model.named_parameters() if n.startswith("last_passes.") and p.requires_grad]
    groups, rates = [{"params": ours}], [args.lr]
    if pi4:
        groups.append({"params": pi4}); rates.append(args.pi4_lr)
    optimiser = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rates, total_steps=args.steps, pct_start=0.05)
    draws = list(torch.utils.data.RandomSampler(names, replacement=True, num_samples=args.steps * args.batch * args.batches_a_step, generator=torch.Generator().manual_seed(0)))
    val, same = [loader(some, args.batch, args.last_passes, args.place, args.fine) for some in (val_names, names[:len(val_names)])]
    weights = {"turn": args.turn_weight}
    recent, best, stale, done, kept = [], {}, 0, 0, args.out / "last.pt"
    if kept.exists():
        saved = torch.load(kept)
        model.load_state_dict(saved["model"]); optimiser.load_state_dict(saved["optimiser"]); schedule.load_state_dict(saved["schedule"])
        best, stale, done = saved["best"], saved["stale"], saved["done"]
        print("going on from step", done // args.batches_a_step, flush=True)
    else:
        print(f"step 0 val: {shown(measured(model, val))}", flush=True)
    clips = loader(names, args.batch, args.last_passes, args.place, args.fine, sampler=draws[done * args.batch:])
    started = time.time()
    for batch, (tokens, truths) in enumerate(clips, done + 1):
        torch.manual_seed(batch)
        made = model(*[t.cuda(non_blocking=True) for t in tokens])
        by_layer = [[errors(model, truth, *one)[0] for *one, truth in zip(*layer, truths)] for layer in made]
        total = sum(weights.get(k, 1) * v for layer in by_layer for one in layer for k, v in one.items())
        (total / len(made) / len(truths) / args.batches_a_step).backward()
        recent += [{k: v.detach() for k, v in one.items()} for one in by_layer[-1]]
        if batch % args.batches_a_step:
            continue
        optimiser.step(); optimiser.zero_grad(); schedule.step()
        step = batch // args.batches_a_step
        if step % args.every:
            continue
        losses = {k: torch.stack([one[k] for one in recent]).mean().item() for k in recent[0]}; recent = []
        assert np.isfinite(list(losses.values())).all(), losses
        seconds = (time.time() - started) / args.every
        scores = measured(model, val)
        print(f"step {step} loss: {shown(losses)} ({seconds:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)\n  val: {shown(scores)}\n  train: {shown(measured(model, same))}", flush=True)
        better = [k for k, sign in {"IoU": 1, "move": -1, "turn deg over 30": -1}.items() if k in scores and sign * scores[k] > sign * best.get(k, -sign * np.inf)]
        best |= {k: scores[k] for k in better}
        stale = 0 if better else stale + 1
        torch.save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(), schedule=schedule.state_dict(), best=best, stale=stale, done=batch), kept.with_suffix(".new"))
        os.replace(kept.with_suffix(".new"), kept)
        if "IoU" in better:
            torch.save(model.state_dict(), args.out / "objects.pt")
        if stale == 3:
            print("stopped: nothing on val better for three vals", flush=True)
            break
        started = time.time()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="*")
    p.add_argument("--train-clips", type=int, help="only the first so many")
    p.add_argument("--look-in-mask", action="store_true", help="each layer's queries look only inside their last mask, a loss on every layer")
    p.add_argument("--last-passes", action="store_true", help="Pi4's last two motion passes and its readout learn too")
    p.add_argument("--place", action="store_true", help="each object's size over the clip, and its distance and centre in every frame, with Pi4's rough depth going in")
    p.add_argument("--fine", action="store_true", help="the masks also see the frames, through a pretrained image network at a quarter and an eighth of their size")
    p.add_argument("--turn", action="store_true", help="each object's turn read by comparing its tokens in frame 0 and in each frame")
    p.add_argument("--pi4-lr", type=float, default=1e-4)
    p.add_argument("--init", type=Path)
    p.add_argument("--turn-weight", type=float, default=0, help="a squared loss on the turn itself")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batches-a-step", type=int, default=1)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
