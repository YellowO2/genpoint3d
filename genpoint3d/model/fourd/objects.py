# box: Pi4 extended, the object decoder (which object every pixel is, and each object's move per frame)
import argparse
import mmap
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from genpoint3d.model.fourd.data import MOVI, movi_clips

QUERIES = 16
WIDTH = 256
FRAMES = 24
GRID = 24
MASK = 96
WORKERS = 6
VAL = [f"f{i:06d}" for i in range(980, 1000)]


def sincos(n, width):
    angles = torch.arange(n)[:, None] / 10000 ** (torch.arange(width // 2)[None] * 2 / width)
    return torch.cat([angles.sin(), angles.cos()], 1)


def rotation_from_6d(six):
    a, b = F.normalize(six[..., :3], dim=-1), six[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


class Objects(nn.Module):
    def __init__(self, layers=4, heads=8, look_in_mask=False, turn_about_centre=False):
        super().__init__()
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
        self.centre = nn.Linear(2 * WIDTH, 3) if turn_about_centre else None

    def forward(self, tokens):
        B, T = tokens.shape[:2]
        memory = self.read(tokens.reshape(B, T, GRID * GRID, 1024).float()) + self.position + self.frame.weight[:T, None]
        with torch.autocast("cuda", torch.bfloat16):
            pixels = self.pixels(memory.reshape(B * T, GRID, GRID, WIDTH).permute(0, 3, 1, 2)).reshape(B, T, WIDTH, MASK, MASK).float()
        queries = self.queries.weight.expand(B, -1, -1)
        made = [self.answers(queries, memory, pixels)] if self.look_in_mask else []
        for layer in self.decoder.layers:
            outside = self.outside(made[-1][1]) if self.look_in_mask else None
            with torch.autocast("cuda", torch.bfloat16):
                queries = layer(queries, memory.flatten(1, 2), memory_mask=outside).float()
            if self.look_in_mask:
                made.append(self.answers(queries, memory, pixels))
        return made or [self.answers(queries, memory, pixels)]

    def outside(self, masks):
        away = F.adaptive_avg_pool2d(masks.detach().flatten(0, 1), GRID).reshape(len(masks), QUERIES, -1) < 0
        away = away & ~away.all(-1, keepdim=True)
        return away.repeat_interleave(self.heads, 0)

    def answers(self, queries, memory, pixels):
        queries = self.norm(queries)
        T = memory.shape[1]
        masks = torch.einsum("bqc,btchw->bqthw", self.mask_key(queries), pixels) / WIDTH ** 0.5
        small = F.adaptive_avg_pool2d(masks.flatten(0, 1), GRID).sigmoid().reshape(len(queries), QUERIES, T, GRID * GRID)
        looked = torch.einsum("bqtn,btnc->bqtc", small, memory) / small.sum(-1, keepdim=True).clamp_min(1e-3)
        six_shift = self.move(torch.cat([queries[:, :, None].expand(-1, -1, T, -1), looked, looked - looked[:, :, :1]], -1))
        rotations, shifts = rotation_from_6d(six_shift[..., :6]), six_shift[..., 6:]
        centres = torch.zeros_like(shifts[:, :, 0])
        if self.centre is not None:
            centres = self.centre(torch.cat([queries, looked[:, :, 0]], -1))
            shifts = shifts + centres[:, :, None] - torch.einsum("bqtij,bqj->bqti", rotations, centres)
        return self.is_object(queries)[..., 0], masks, rotations, shifts, centres


def tokens_past_page_cache(path):
    size = os.path.getsize(path)
    buffer = mmap.mmap(-1, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)
    file = os.open(path, os.O_RDONLY | os.O_DIRECT)
    assert os.readv(file, [buffer]) == size, path
    os.close(file)
    count = FRAMES * GRID * GRID * 1024
    return torch.frombuffer(buffer, dtype=torch.float16, count=count, offset=size - 2 * count).reshape(FRAMES, GRID * GRID, 1024)


class Clips(torch.utils.data.Dataset):
    def __init__(self, names):
        self.names = names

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
        return tokens_past_page_cache(MOVI / f"{name}.pi4motion384.npy"), truth


def stacked(items):
    return torch.stack([tokens for tokens, _ in items]), [truth for _, truth in items]


def loader(names, batch, **options):
    return torch.utils.data.DataLoader(Clips(names), batch, collate_fn=stacked, num_workers=WORKERS, pin_memory=True, persistent_workers=True, **options)


def moved(points, rotations, shifts):
    return torch.einsum("ktij,knj->ktni", rotations, points) + shifts[:, :, None]


def turn_degrees(made, true):
    cosine = ((made.transpose(-1, -2) @ true).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(cosine.clamp(-1, 1).acos()).mean(1)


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


def errors(is_object, masks, rotations, shifts, centres, truth):
    truth = {k: v.cuda(non_blocking=True) for k, v in truth.items()}
    true_masks = (truth["labels"][None] == truth["bodies"][:, None, None, None] + 1).float()
    rows, columns = matched(is_object, masks, true_masks)
    wanted = torch.zeros_like(is_object); wanted[rows] = 1
    class_error = F.binary_cross_entropy_with_logits(is_object, wanted)
    mask_error = mask_costs(masks[rows], true_masks[columns]).diagonal().mean()
    target = moved(truth["points"][columns], truth["rotations"][columns], truth["shifts"][columns])
    made = moved(truth["points"][columns], rotations[rows], shifts[rows])
    move_errors = (made - target).norm(dim=-1).mean((1, 2)) / truth["size"][columns]
    centre_errors = (centres[rows] - truth["points"][columns].mean(1)).norm(dim=-1) / truth["size"][columns]
    return class_error, mask_error, move_errors, centre_errors, turn_degrees(rotations[rows].detach(), truth["rotations"][columns]), (masks[rows] > 0, true_masks[columns] > 0)


def measured(model, clips):
    model.eval()
    ious, moves, turns = [], [], []
    with torch.no_grad():
        for tokens, truths in clips:
            for *made, truth in zip(*model(tokens.cuda(non_blocking=True))[-1], truths):
                _, _, move_errors, _, turn_errors, (seen, wanted) = errors(*made, truth)
                ious.append(((seen & wanted).sum((1, 2, 3)) / (seen | wanted).sum((1, 2, 3)).clamp_min(1)).mean().item())
                moves.append(move_errors.mean().item())
                turns.append(turn_errors.mean().item())
    model.train()
    return float(np.mean(ious)), float(np.mean(moves)), float(np.mean(turns))


def train(args):
    names = args.clips or [n for n in movi_clips() if (MOVI / f"{n}.pi4motion384.npy").exists() and n not in VAL][:args.train_clips]
    val_names = args.clips or VAL
    print(len(names), "train clips,", len(val_names), "val clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model = Objects(look_in_mask=args.look_in_mask, turn_about_centre=args.turn_about_centre).cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    draws = torch.utils.data.RandomSampler(names, replacement=True, num_samples=args.steps * args.batch, generator=torch.Generator().manual_seed(0))
    clips = loader(names, args.batch, sampler=draws)
    val, same = loader(val_names, args.batch), loader(names[:len(val_names)], args.batch)
    iou, move, turn = measured(model, val)
    print(f"step 0 val mask IoU {iou:.3f}, move error {move:.3f} object sizes, turn error {turn:.1f} deg", flush=True)
    recent, best, started = [], 0, time.time()
    for step, (tokens, truths) in enumerate(clips, 1):
        made = model(tokens.cuda(non_blocking=True))
        by_layer = torch.stack([torch.stack([torch.stack([c, m, v.mean(), a.mean()]) for c, m, v, a, _, _ in (errors(*one, truth) for *one, truth in zip(*layer, truths))]).mean(0) for layer in made])
        counted = by_layer if args.turn_about_centre else by_layer[:, :3]
        optimiser.zero_grad(); counted.sum(1).mean().backward(); optimiser.step(); schedule.step()
        recent.append(by_layer[-1, :3].detach())
        if step % args.every == 0:
            c, m, v = torch.stack(recent).mean(0).tolist(); recent = []
            seconds = (time.time() - started) / args.every
            iou, move, turn = measured(model, val)
            train_iou, train_move, train_turn = measured(model, same)
            print(f"step {step} loss class {c:.3f} mask {m:.3f} move {v:.3f}; mask IoU train {train_iou:.3f} val {iou:.3f}, move error train {train_move:.3f} val {move:.3f} object sizes, turn error train {train_turn:.1f} val {turn:.1f} deg ({seconds:.2f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
            if iou > best:
                best = iou
                torch.save(model.state_dict(), args.out / "objects.pt")
            started = time.time()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="*")
    p.add_argument("--train-clips", type=int, help="only the first so many")
    p.add_argument("--look-in-mask", action="store_true", help="each layer's queries look only inside their last mask, a loss on every layer")
    p.add_argument("--turn-about-centre", action="store_true", help="each object turns about its own predicted centre, not the camera")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
