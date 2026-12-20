# correct box, trained: the refiner learns to turn and move the object from its true pose of the frame before (plus a little noise) to its true pose now; the scorer learns to pick, among poses near the true one, the closest
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from genpoint3d.data.clips import load, split
import torch.nn.functional as F

from genpoint3d.model.fourd.correct import REFINE_CROP, SCORE_CROP, Correct, frame, steps
from genpoint3d.model.fourd.data import COLOURED, KUBRIC_VAL, MOVI

BATCH = 16
NOISE_DEG, NOISE_RADII = 2.0, 0.02
MIN_CELLS = 8
VAL_SAMPLES = 256
GROUP = 4


class Clip:
    def __init__(self, name, data, weights, shapes):
        if name.startswith("f"):
            camera = np.load(MOVI / f"{name}.camera.npz")
            self.rgb, self.depth = np.load(MOVI / f"{name}.npy", mmap_mode="r"), np.load(MOVI / f"{name}.depth384.npy", mmap_mode="r")
            H, W = camera["hw"]
            self.K = camera["intrinsics"] * np.array([[self.rgb.shape[2] / W], [self.rgb.shape[1] / H], [1.0]])
            self.in_cam = camera["extrinsics"][None].astype(np.float64) @ np.load(MOVI / f"{name}.poses.npy").astype(np.float64)
            self.labels, cache = np.load(MOVI / f"{name}.labels.npy"), MOVI
        else:
            clip, _ = load(Path(data) / "kubric" / name, "true", "tracking")
            self.rgb, self.depth = clip.frames, clip.depth
            self.K = np.repeat(clip.intrinsics[None], len(clip.frames), 0)
            self.in_cam = clip.world_to_cam[None] @ np.linalg.inv(clip.world_to_cam[0]) @ np.load(KUBRIC_VAL / f"{name}.poses.npy").astype(np.float64)
            self.labels, cache = np.load(KUBRIC_VAL / f"{name}.labels.npy"), KUBRIC_VAL
        self.correct = Correct(cache / f"{name}.meshes.npz", weights, shapes)
        cells = np.stack([(self.labels == b + 1).sum((1, 2)) for b in range(len(self.in_cam))], 1)
        shaped = [(shapes / f"{a}.npz").exists() for a in self.correct.assets]
        self.pairs = [(b + 1, t) for t in range(1, len(self.labels)) for b in range(len(self.in_cam)) if cells[t, b] >= MIN_CELLS and shaped[b]]

    def example(self, b, t, rng):
        mesh, diameter, centre = self.correct.body(b)
        radius = diameter / 2
        to_centre = np.eye(4)
        to_centre[:3, 3] = centre
        true, start = self.in_cam[b - 1, t] @ to_centre, self.in_cam[b - 1, t - 1] @ to_centre
        axis = rng.normal(size=3)
        start[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, NOISE_DEG))).as_matrix() @ start[:3, :3]
        start[:3, 3] += rng.uniform(-1, 1, 3) * NOISE_RADII * radius
        rgb, xyz, K = frame(self.rgb[t], self.depth[t], self.K[t])
        A, B = self.correct.pairs(mesh, torch.tensor(start[None], dtype=torch.float32, device="cuda"), rgb, xyz, K, radius, REFINE_CROP, 0.001)
        wanted_turn = Rotation.from_matrix(start[:3, :3] @ true[:3, :3].T).as_rotvec()
        return A[0], B[0], true[:3, 3] - start[:3, 3], wanted_turn, radius


    def scored(self, b, t, rng):
        mesh, diameter, centre = self.correct.body(b)
        radius = diameter / 2
        to_centre = np.eye(4)
        to_centre[:3, 3] = centre
        true = self.in_cam[b - 1, t] @ to_centre
        poses = np.repeat(true[None], GROUP, 0)
        for p in poses:
            big = rng.random() < 0.5
            axis, way = rng.normal(size=3), rng.normal(size=3)
            p[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, 20 if big else 3))).as_matrix() @ p[:3, :3]
            p[:3, 3] += way / np.linalg.norm(way) * rng.uniform(0, 0.15 if big else 0.03) * radius
        points = mesh["pos"].double().cpu().numpy()
        gap = np.linalg.norm(points @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3] - (points @ true[:3, :3].T + true[:3, 3]), axis=-1).mean(-1)
        rgb, xyz, K = frame(self.rgb[t], self.depth[t], self.K[t])
        A, B = self.correct.pairs(mesh, torch.tensor(poses, dtype=torch.float32, device="cuda"), rgb, xyz, K, radius, SCORE_CROP, 0.1)
        return A, B, int(gap.argmin())


@torch.no_grad()
def score_batch(chosen, rng):
    parts = list(zip(*[c.scored(b, t, rng) for c, b, t in chosen]))
    return torch.cat(parts[0]), torch.cat(parts[1]), torch.tensor(parts[2], device="cuda")


def score_losses(scorer, inputs):
    A, B, best = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = scorer(A, B, L=GROUP)["score_logit"].float()
    return F.cross_entropy(logits, best, reduction="none"), logits.argmax(1) == best


@torch.no_grad()
def score_checked(scorer, val):
    loss, right = zip(*[score_losses(scorer, inputs) for inputs in val])
    return float(torch.cat(loss).mean()), float(torch.cat(right).float().mean())


def drawn(clips, count, rng):
    every = [(c, *p) for c in clips for p in c.pairs]
    return [every[i] for i in rng.integers(len(every), size=count)]


@torch.no_grad()
def batch(chosen, rng):
    parts = list(zip(*[c.example(b, t, rng) for c, b, t in chosen]))
    return torch.stack(parts[0]), torch.stack(parts[1]), *(torch.tensor(np.array(x), dtype=torch.float32, device="cuda") for x in parts[2:])


def losses(refiner, inputs):
    A, B, wanted_move, wanted_turn, radius = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = refiner(A, B)
    move, turn = steps(out, radius[:, None])
    return ((move - wanted_move) / radius[:, None]).abs().sum(-1) + (turn - wanted_turn).abs().sum(-1), move, turn


@torch.no_grad()
def checked(refiner, val):
    loss, turned, moved = [], [], []
    for inputs in val:
        each, move, turn = losses(refiner, inputs)
        _, _, wanted_move, wanted_turn, radius = inputs
        loss.append(each.cpu().numpy())
        turned.append(np.degrees((Rotation.from_rotvec(turn.double().cpu().numpy()).inv() * Rotation.from_rotvec(wanted_turn.double().cpu().numpy())).magnitude()))
        moved.append((torch.linalg.norm(move - wanted_move, dim=-1) / radius).cpu().numpy())
    return float(np.median(np.concatenate(loss))), float(np.median(np.concatenate(turned))), float(np.median(np.concatenate(moved)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--train", nargs="+", required=True, help="MOVi clips (f000700) or Kubric val clips (000000)")
    p.add_argument("--val", nargs="+", help="default: the Kubric val clips with meshes")
    p.add_argument("--part", choices=("refiner", "scorer"), default="refiner")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="refiner weights to start from; default FoundationPose's released ones")
    p.add_argument("--shapes", type=Path, default=COLOURED, help="each asset's mesh: the true ones, or blocks made from its cube's cells")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    val_names = args.val or [Path(c).name for c in split(args.data, "val") if (KUBRIC_VAL / f"{Path(c).name}.meshes.npz").exists()]
    val_clips, train = [Clip(n, args.data, args.init, args.shapes) for n in val_names], [Clip(n, args.data, args.init, args.shapes) for n in args.train]
    scoring = args.part == "scorer"
    net = train[0].correct.scorer if scoring else train[0].correct.refiner
    made, lost, check = (score_batch, lambda n, x: score_losses(n, x)[0], score_checked) if scoring else (batch, lambda n, x: losses(n, x)[0], checked)
    picked = drawn(val_clips, VAL_SAMPLES, np.random.default_rng(0))
    val_rng = np.random.default_rng(1)
    val = [made(picked[i:i + BATCH], val_rng) for i in range(0, len(picked), BATCH)]
    best = check(net, val)
    print(f"{len(train)} train clips, {sum(len(c.pairs) for c in train)} body-frames; step 0 val {best}", flush=True)
    optimiser = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng, seen, began, best_step = np.random.default_rng(2), [], time.time(), 0
    for step in range(1, args.steps + 1):
        each = lost(net, made(drawn(train, BATCH, rng), rng))
        optimiser.zero_grad()
        each.mean().backward()
        optimiser.step()
        seen.append(each.mean().item())
        if step % args.every == 0:
            result = check(net, val)
            print(f"step {step} ({(time.time() - began) / step:.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB) train loss {np.mean(seen):.5f}, val {result}", flush=True)
            seen = []
            if result[0] < best[0]:
                best, best_step = result, step
                torch.save(net.state_dict(), args.out / f"{args.part}_best.pt")
            if step - best_step >= 3 * args.every:
                print(f"step {step}: val has not improved over the last three vals; best step {best_step}", flush=True)
                break


if __name__ == "__main__":
    main()
