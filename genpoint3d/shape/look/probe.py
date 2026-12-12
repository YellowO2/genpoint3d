"""Step 3 look, a one-off probe: does the pose sit in the fine stage's last tokens, what a taught head says, and what moves still bodies in its rollout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.utils.data import DataLoader

from genpoint3d.shape.learn.val_loss import val_loss
from genpoint3d.shape.load_stage import load_stage
from genpoint3d.shape.look.learn import VAL_ITEMS, VAL_SEED, spread
from genpoint3d.shape.look.LookExamples import LookExamples
from genpoint3d.shape.look.rollout import clip_arrays
from genpoint3d.shape.look.main import attach, look_conditions, look_losses, look_start, looked, turn_distance, turn_of
from genpoint3d.shape.ShapeLayers import CHANNELS, ShapeLayers

FIT_SEED, TEST_SEED, TEST_ITEMS, STEPS, BATCH, RATE, WIDTH = 1, 2, 64, 800, 32, 1e-3, 64
LARGE_DEG = 20.0
SIDE = 16
POSITIONS = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, SIDE)] * 3, indexing="ij"), -1).view(-1, 3)


class Keep(nn.Module):
    def forward(self, tokens):
        return tokens


class MeanHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(CHANNELS, CHANNELS), nn.SiLU(), nn.Linear(CHANNELS, 9))

    def forward(self, tokens):
        return self.pose(tokens.mean(1))


class MomentHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(CHANNELS, WIDTH)
        self.pose = nn.Sequential(nn.Linear(4 * WIDTH, CHANNELS), nn.SiLU(), nn.Linear(CHANNELS, 9))

    def forward(self, tokens):
        local = self.local(tokens)
        moments = torch.einsum("nd,bnw->bdw", POSITIONS.to(tokens.device), local) / len(POSITIONS)
        return self.pose(torch.cat([local.mean(1), moments.flatten(1)], 1))


def rotvec(R):
    return Rotation.from_matrix(R.double().cpu().numpy()).as_rotvec()


def stats(name, said, true):
    said, true = np.asarray(said).reshape(len(said), -1), np.asarray(true).reshape(len(true), -1)
    corr = np.corrcoef(said.ravel(), true.ravel())[0, 1] if said.std() > 0 else float("nan")
    print(f"  {name}: |said| {np.abs(said).mean():.4f} said mean {np.round(said.mean(0), 4)} |true| {np.abs(true).mean():.4f} "
          f"L1 said {np.abs(said - true).mean():.4f} L1 zero {np.abs(true).mean():.4f} corr {corr:.3f}", flush=True)


@torch.no_grad()
def head_says(layers, folders, gso, error, first_sight, device):
    examples = LookExamples(folders, gso, error, seed=VAL_SEED)
    examples.items = spread(examples.items, 4 * VAL_ITEMS)
    generator = torch.Generator(device).manual_seed(VAL_SEED)
    rows = {k: [] for k in ("turn", "true_turn", "move", "true_move", "speed", "true_speed", "spin", "true_spin", "visible", "true_visible")}
    for b in DataLoader(examples, batch_size=4, num_workers=8):
        _, out = looked(layers, *look_start(layers.encode(b["target"].to(device)), generator), look_conditions(layers, b, device, first_sight))
        rows["turn"] += [np.degrees(rotvec(R)) for R in out["turn"]]
        rows["true_turn"] += [np.degrees(rotvec(R)) for R in b["turn"]]
        for k in ("move", "speed", "spin"):
            rows[k] += out[k].cpu().tolist()
            rows["true_" + k] += b[k].tolist()
        rows["visible"] += torch.sigmoid(out["visible"]).cpu().tolist()
        rows["true_visible"] += b["visible"].tolist()
    print(f"taught head on {len(examples)} held body-frames, {error} errors (turn as rotation vector in deg, move in cells):", flush=True)
    for k in ("turn", "move", "speed", "spin", "visible"):
        stats(k, rows[k], rows["true_" + k])


@torch.no_grad()
def tokens_of(layers, folders, gso, seed, count, device):
    examples = LookExamples(folders, gso, "mixed", seed=seed)
    examples.items = spread(examples.items, count)
    generator = torch.Generator(device).manual_seed(seed)
    tokens, turns, moves = [], [], []
    for b in DataLoader(examples, batch_size=4, num_workers=8):
        _, kept = looked(layers, *look_start(layers.encode(b["target"].to(device)), generator), look_conditions(layers, b, device, False))
        tokens.append(kept.half())
        turns.append(b["turn"].to(device))
        moves.append(b["move"].to(device))
    return torch.cat(tokens), torch.cat(turns), torch.cat(moves)


def pose_errors(out, turn, move):
    return torch.rad2deg(turn_distance(turn_of(out[:, :6]), turn)), (out[:, 6:9] - move).norm(dim=-1)


def report(name, out, turn, move):
    deg, cells = pose_errors(out, turn, move)
    large = torch.rad2deg(turn_distance(torch.eye(3, device=turn.device).expand_as(turn), turn)) > LARGE_DEG
    parts = [f"{part} turn median {deg[keep].median():.2f} deg" for part, keep in (("small", ~large), ("large", large)) if keep.any()]
    print(f"  {name}: " + ", ".join(parts) + f", move median {cells.median():.3f} cells", flush=True)


def probe(head, fit, test, device):
    head = head.to(device)
    nn.init.zeros_(head.pose[-1].weight)
    nn.init.zeros_(head.pose[-1].bias)
    optimiser = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=0.0)
    generator = torch.Generator(device).manual_seed(0)
    for step in range(STEPS):
        pick = torch.randint(len(fit[0]), (BATCH,), generator=generator, device=device)
        deg, cells = pose_errors(head(fit[0][pick].float()), fit[1][pick], fit[2][pick])
        loss = torch.deg2rad(deg).mean() + cells.mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        said = lambda tokens: torch.cat([head(chunk.float()) for chunk in tokens.split(BATCH)])
        print(f" {type(head).__name__} after {STEPS} steps:", flush=True)
        report("fit set", said(fit[0]), fit[1], fit[2])
        report("test set", said(test[0]), test[1], test[2])


def still_drift(rolled_folder, clips):
    turns, moves = [], []
    for file in sorted(Path(rolled_folder).glob("*.npz")):
        saved, rolled = clip_arrays(str(Path(clips) / file.stem)), np.load(file)
        for k in rolled["found"]:
            if saved["moving"][k]:
                continue
            poses = rolled[f"pose{k}"]
            first = int(np.flatnonzero(saved["seen"][:, k])[0])
            steps = [poses[t - 1, :3, :3].T @ poses[t, :3, :3] for t in range(first + 1, len(poses))]
            turns += [np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())) for R in steps]
            moves += [np.linalg.norm(poses[t, :3, 3] - poses[t - 1, :3, 3]) * 100 for t in range(first + 1, len(poses))]
    print(f"still bodies in {rolled_folder}: per-frame turn median {np.median(turns):.2f} deg (p90 {np.percentile(turns, 90):.2f}), "
          f"per-frame move median {np.median(moves):.2f} cm (p90 {np.percentile(moves, 90):.2f}), {len(turns)} body-frames", flush=True)


def layers_with(args, look):
    layers = ShapeLayers(args.weights, image=True).cuda()
    load_stage(layers, args.start, False)
    attach(layers, False, look is not None)
    if look:
        load_stage(layers, look, False)
    return layers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--gso", required=True)
    p.add_argument("--clips", required=True, type=Path)
    p.add_argument("--start", required=True)
    p.add_argument("--look", required=True, help="a taught look, made with --sees-latent")
    p.add_argument("--clip", required=True, help="the one clip the head-only probe fits")
    p.add_argument("--val", nargs="+", required=True)
    p.add_argument("--rolled", nargs="+", required=True, help="rolled folders of the tries")
    args = p.parse_args()
    for folder in args.rolled:
        still_drift(folder, args.clips)
    device = torch.device("cuda")
    val = [args.clips / name for name in args.val]
    val_examples = LookExamples(val, args.gso, "mixed", seed=VAL_SEED)
    val_examples.items = spread(val_examples.items, VAL_ITEMS)
    val_batches = list(DataLoader(val_examples, batch_size=4, num_workers=8))
    for name, look in (("start", None), ("taught", args.look)):
        layers = layers_with(args, look)
        terms = val_loss(layers, "fine", val_batches, device, lambda *a: look_losses(*a, first_sight=False))
        print(f"val by term, {name}: total {sum(terms.values()):.4f} " + " ".join(f"{k} {v:.4f}" for k, v in terms.items()), flush=True)
    for error in ("small", "large"):
        head_says(layers, val, args.gso, error, False, device)
    clip = [args.clips / args.clip]
    for name, look in (("start, new crop only", None), ("taught, sees latent", args.look)):
        layers = layers_with(args, look)
        layers.stages["fine"].look = Keep()
        fit = tokens_of(layers, clip, args.gso, FIT_SEED, 10 ** 6, device)
        test = tokens_of(layers, clip, args.gso, TEST_SEED, TEST_ITEMS, device)
        print(f"head-only probe on frozen last tokens of {args.clip}, {name}: {len(fit[0])} fit, {len(test[0])} test body-frames", flush=True)
        report("identity", torch.zeros(len(test[1]), 9, device=device), test[1], test[2])
        probe(MeanHead(), fit, test, device)
        probe(MomentHead(), fit, test, device)
        del layers, fit, test
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
