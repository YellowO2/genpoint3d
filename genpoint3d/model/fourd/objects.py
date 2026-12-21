# box: Pi4 extended, the object decoder (which object every pixel is, and each object's move per frame)
import argparse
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


def sincos(n, width):
    angles = torch.arange(n)[:, None] / 10000 ** (torch.arange(width // 2)[None] * 2 / width)
    return torch.cat([angles.sin(), angles.cos()], 1)


def rotation_from_6d(six):
    a, b = F.normalize(six[..., :3], dim=-1), six[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


class Objects(nn.Module):
    def __init__(self, layers=4, heads=8):
        super().__init__()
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

    def forward(self, tokens):
        T = tokens.shape[0]
        memory = self.read(tokens.reshape(T, GRID * GRID, 1024).float()) + self.position[None] + self.frame.weight[:T, None]
        queries = self.decoder(self.queries.weight[None], memory.reshape(1, T * GRID * GRID, WIDTH))[0]
        pixels = self.pixels(memory.reshape(T, GRID, GRID, WIDTH).permute(0, 3, 1, 2))
        masks = torch.einsum("qc,tchw->qthw", self.mask_key(queries), pixels) / WIDTH ** 0.5
        small = F.adaptive_avg_pool2d(masks, GRID).sigmoid().reshape(QUERIES, T, GRID * GRID)
        looked = torch.einsum("qtn,tnc->qtc", small, memory) / small.sum(-1, keepdim=True).clamp_min(1e-3)
        six_shift = self.move(torch.cat([queries[:, None].expand(-1, T, -1), looked, looked - looked[:, :1]], -1))
        return self.is_object(queries)[:, 0], masks, rotation_from_6d(six_shift[..., :6]), six_shift[..., 6:]


class Clip:
    def __init__(self, name):
        self.name = name
        labels = torch.from_numpy(np.load(MOVI / f"{name}.labels.npy").astype(np.int64))
        extrinsics = np.load(MOVI / f"{name}.camera.npz")["extrinsics"].astype(np.float64)
        poses = np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
        surface = np.load(MOVI / f"{name}.surface.npy").astype(np.float64)
        bodies = [k for k in range(len(poses)) if (labels == k + 1).any()]
        self.masks = torch.stack([labels == k + 1 for k in bodies])
        first = extrinsics[0] @ poses[bodies, :1]
        moves = extrinsics[0] @ poses[bodies] @ np.linalg.inv(poses[bodies, :1]) @ np.linalg.inv(extrinsics[0])
        self.points = torch.from_numpy(np.einsum("kij,knj->kni", first[:, 0, :3, :3], surface[bodies]) + first[:, 0, None, :3, 3]).float()
        self.rotations, self.shifts = torch.from_numpy(moves[..., :3, :3]).float(), torch.from_numpy(moves[..., :3, 3]).float()
        self.size = (self.points.amax(1) - self.points.amin(1)).norm(dim=-1)

    def tokens(self):
        return torch.from_numpy(np.load(MOVI / f"{self.name}.pi4motion384.npy")).cuda(non_blocking=True)

    def on_gpu(self):
        moved = object.__new__(Clip)
        moved.name, moved.tokens = self.name, self.tokens
        for k in ["points", "rotations", "shifts", "size"]:
            setattr(moved, k, getattr(self, k).cuda())
        moved.masks = self.masks.cuda().float()
        return moved


def moved(points, rotations, shifts):
    return torch.einsum("ktij,knj->ktni", rotations, points) + shifts[:, :, None]


def mask_costs(masks, wanted):
    logits, wanted = masks.flatten(1), wanted.flatten(1)
    positive = F.softplus(-logits) @ wanted.T
    negative = F.softplus(logits) @ (1 - wanted).T
    probability = logits.sigmoid()
    dice = 1 - (2 * probability @ wanted.T + 1) / (probability.sum(1, keepdim=True) + wanted.sum(1)[None] + 1)
    return (positive + negative) / logits.shape[1] + dice


def matched(is_object, masks, clip):
    with torch.no_grad():
        cost = mask_costs(masks, clip.masks) - is_object.sigmoid()[:, None]
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(rows, device=masks.device), torch.as_tensor(columns, device=masks.device)


def losses(model, clip):
    clip = clip.on_gpu()
    is_object, masks, rotations, shifts = model(clip.tokens())
    rows, columns = matched(is_object, masks, clip)
    wanted = torch.zeros_like(is_object); wanted[rows] = 1
    class_error = F.binary_cross_entropy_with_logits(is_object, wanted)
    mask_error = mask_costs(masks[rows], clip.masks[columns]).diagonal().mean()
    target = moved(clip.points[columns], clip.rotations[columns], clip.shifts[columns])
    made = moved(clip.points[columns], rotations[rows], shifts[rows])
    move_error = ((made - target).norm(dim=-1).mean((1, 2)) / clip.size[columns]).mean()
    return class_error, mask_error, move_error, (masks[rows] > 0, clip.masks[columns] > 0)


def measured(model, clips):
    model.eval()
    ious, moves = [], []
    with torch.no_grad():
        for clip in clips:
            _, _, move_error, (made, wanted) = losses(model, clip)
            ious.append(((made & wanted).sum((1, 2, 3)) / (made | wanted).sum((1, 2, 3)).clamp_min(1)).mean().item())
            moves.append(move_error.item())
    model.train()
    return float(np.mean(ious)), float(np.mean(moves))


def train(args):
    names = args.clips or movi_clips()[:-args.held_out]
    clips = [Clip(n) for n in names]
    val = [Clip(n) for n in (args.clips or movi_clips()[-args.held_out:])]
    print(len(clips), "train clips,", len(val), "val clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model = Objects().cuda()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    rng, recent = np.random.default_rng(0), []
    iou, move = measured(model, val)
    print(f"step 0 val mask IoU {iou:.3f}, move error {move:.3f} object sizes", flush=True)
    for step in range(1, args.steps + 1):
        class_error, mask_error, move_error, _ = losses(model, clips[rng.integers(len(clips))])
        optimiser.zero_grad(); (class_error + mask_error + move_error).backward(); optimiser.step(); schedule.step()
        recent.append((class_error.item(), mask_error.item(), move_error.item()))
        if step % args.every == 0:
            c, m, v = np.mean(recent, 0); recent = []
            iou, move = measured(model, val)
            train_iou, train_move = measured(model, clips[:len(val)])
            print(f"step {step} loss class {c:.3f} mask {m:.3f} move {v:.3f}; mask IoU train {train_iou:.3f} val {iou:.3f}, move error train {train_move:.3f} val {move:.3f} object sizes ({torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True)
            torch.save(model.state_dict(), args.out / "objects.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="*")
    p.add_argument("--held-out", type=int, default=20)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())


if __name__ == "__main__":
    main()
