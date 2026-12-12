"""Step 3 look, FoundationPose's refiner fine-tuned on imagined shapes: each body's mesh rendered where tracking starts it, at its true pose of the frame before plus a little noise, beside the real crop, L2 on the move and turn back to the true pose."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import estimater
import nvdiffrast.torch as dr
import torch
from estimater import PoseRefinePredictor, compute_mesh_diameter, depth2xyzmap_batch, make_crop_data_batch, make_mesh_tensors
from scipy.spatial.transform import Rotation

from genpoint3d.shape.evaluate.foundationpose.run import tabletop_depth_filters
from genpoint3d.shape.evaluate.released import depth_of, meshes
from genpoint3d.shape.look.rollout import clip_arrays

NOISE_M = np.array([0.02, 0.02, 0.05])
NOISE_DEG = 5.0
BATCH = 16
VAL_SAMPLES = 256
START_BINS_CM = (("under 6 cm", 0, 6), ("6-20 cm", 6, 20), ("over 20 cm", 20, np.inf))


class Bodies:
    def __init__(self, folders, gso, imagined):
        self.saved = {folder.name: clip_arrays(str(folder)) for folder in folders}
        self.gso, self.imagined, self.prepared = gso, imagined, {}
        self.pairs, self.moving_pairs = [], []
        for name, saved in self.saved.items():
            for k, mesh in meshes(saved, gso, imagined and imagined / f"{name}.npz").items():
                centre = (mesh.vertices.max(0) + mesh.vertices.min(0)) / 2
                centred = mesh.copy()
                centred.vertices = centred.vertices - centre
                self.prepared[name, k] = (centred, make_mesh_tensors(centred), compute_mesh_diameter(model_pts=centred.vertices, n_sample=10000), centre)
                starts = [(name, k, t) for t in np.flatnonzero(saved["seen"][1:, k]) + 1]
                self.pairs += starts
                self.moving_pairs += starts if saved["moving"][k] else []
        print(f"{len(self.saved)} clips, {len(self.prepared)} bodies, {len(self.pairs)} seen body-frames after the first frame, {len(self.moving_pairs)} moving", flush=True)

    def draw(self, rng, count, pairs):
        return [(*pairs[i], *self.tracking_start(rng, *pairs[i])) for i in rng.integers(len(pairs), size=count)]

    def tracking_start(self, rng, name, k, t):
        before, now = (in_camera(self.saved[name], k, u, self.prepared[name, k][3]) for u in (t - 1, t))
        turn, move = noise(rng)
        return turn @ before[:3, :3] @ now[:3, :3].T, before[:3, 3] + move - now[:3, 3]


def in_camera(saved, k, t, centre):
    pose = saved["world_to_cam"][t] @ saved["pose"][t, k]
    pose[:3, 3] += pose[:3, :3] @ centre
    return pose


def noise(rng):
    axis = rng.normal(size=3)
    turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(0, NOISE_DEG))).as_matrix()
    return turn, rng.uniform(-1, 1, 3) * NOISE_M


def pair(bodies, refiner, glctx, name, k, t, turn, move):
    saved = bodies.saved[name]
    centred, tensors, diameter, centre = bodies.prepared[name, k]
    true = in_camera(saved, k, t, centre)
    start = true.copy()
    start[:3, :3], start[:3, 3] = turn @ true[:3, :3], true[:3, 3] + move
    K = saved["intrinsics"]
    depth = torch.as_tensor(depth_of(saved, t), device="cuda", dtype=torch.float)
    depth = estimater.bilateral_filter_depth(estimater.erode_depth(depth, radius=2, device="cuda"), radius=2, device="cuda")
    xyz = depth2xyzmap_batch(depth[None], torch.as_tensor(K, device="cuda", dtype=torch.float)[None], zfar=np.inf)[0]
    data = make_crop_data_batch(refiner.cfg.input_resize, torch.as_tensor(start[None], device="cuda", dtype=torch.float), centred,
                                torch.as_tensor(np.asarray(saved["frames"][t]), device="cuda", dtype=torch.float), depth, K,
                                crop_ratio=refiner.cfg["crop_ratio"], xyz_map=xyz, cfg=refiner.cfg, glctx=glctx, mesh_tensors=tensors,
                                dataset=refiner.dataset, mesh_diameter=diameter)
    rendered, real = (torch.cat([rgb, xyz_map], 1).float().clone() for rgb, xyz_map in ((data.rgbAs, data.xyz_mapAs), (data.rgbBs, data.xyz_mapBs)))
    wanted_turn = Rotation.from_matrix(start[:3, :3] @ true[:3, :3].T).as_rotvec()
    return rendered[0], real[0], true[:3, 3] - start[:3, 3], wanted_turn, diameter / 2


def batch(bodies, refiner, glctx, drawn):
    parts = list(zip(*[pair(bodies, refiner, glctx, *d) for d in drawn]))
    return torch.stack(parts[0]), torch.stack(parts[1]), *(torch.as_tensor(np.array(x), device="cuda", dtype=torch.float) for x in parts[2:])


def update(refiner, output, radius):
    cfg = refiner.cfg
    assert cfg["trans_rep"] == "tracknet" and cfg["rot_rep"] == "axis_angle", (cfg["trans_rep"], cfg["rot_rep"])
    if cfg["normalize_xyz"]:
        move = output["trans"] * radius[:, None]
    else:
        normaliser = cfg["trans_normalizer"]
        move = torch.tanh(output["trans"]) * torch.as_tensor(normaliser if isinstance(normaliser, float) else list(normaliser), device="cuda")
    return move, torch.tanh(output["rot"]) * cfg["rot_normalizer"]


def losses(refiner, inputs):
    rendered, real, wanted_move, wanted_turn, radius = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = refiner.model(rendered, real)
    move, turn = update(refiner, {k: v.float() for k, v in output.items()}, radius)
    move_error, turn_error = (move - wanted_move) / radius[:, None], turn - wanted_turn
    return (move_error ** 2).sum(-1) + (turn_error ** 2).sum(-1), move, turn


@torch.no_grad()
def checked(bodies, refiner, glctx, drawn):
    before, after, loss = [], [], []
    for at in range(0, len(drawn), BATCH):
        inputs = batch(bodies, refiner, glctx, drawn[at:at + BATCH])
        each, move, turn = losses(refiner, inputs)
        _, _, wanted_move, wanted_turn, _ = inputs
        moved = (Rotation.from_rotvec(turn.double().cpu().numpy()).inv() * Rotation.from_rotvec(wanted_turn.double().cpu().numpy())).magnitude()
        before.append(np.stack([np.degrees(np.linalg.norm(wanted_turn.cpu().numpy(), axis=-1)), 100 * np.linalg.norm(wanted_move.cpu().numpy(), axis=-1)], 1))
        after.append(np.stack([np.degrees(moved), 100 * np.linalg.norm((move - wanted_move).cpu().numpy(), axis=-1)], 1))
        loss.append(each.cpu().numpy())
    before, after, loss = np.concatenate(before), np.concatenate(after), np.concatenate(loss)
    bins = {}
    for label, low, high in START_BINS_CM:
        inside = (before[:, 1] >= low) & (before[:, 1] < high)
        if not inside.any():
            raise SystemExit(f"no val start is {label} off")
        bins[label] = {"n": int(inside.sum()), "loss": float(loss[inside].mean()), "turn": float(np.median(after[inside, 0])), "move": float(np.median(after[inside, 1]))}
    return float(loss.mean()), np.median(before, 0), np.median(after, 0), bins


def report(label, result):
    loss, before, after, bins = result
    by_start = "; ".join(f"{name} (n {b['n']}): loss {b['loss']:.4f}, {b['turn']:.1f} deg, {b['move']:.2f} cm" for name, b in bins.items())
    print(f"{label}: loss {loss:.4f}; median turn {before[0]:.1f} -> {after[0]:.1f} deg, move {before[1]:.2f} -> {after[1]:.2f} cm; by start move: {by_start}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="*", default=[], type=Path, help="clip folders written by look.prep to learn on; none: only check")
    p.add_argument("--val", nargs="+", type=Path, required=True, help="clip folders written by look.prep to check on")
    p.add_argument("--gso", required=True)
    p.add_argument("--imagined", type=Path, help="folder of imagined meshes written by evaluate.imagined; none: the true meshes")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--minutes", type=float, default=np.inf, help="stop learning after this long")
    p.add_argument("--must-fall", type=float, help="fail unless the best val loss ends below this fraction of the released refiner's")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tabletop_depth_filters()
    refiner, glctx = PoseRefinePredictor(), dr.RasterizeCudaContext()
    torch.set_default_tensor_type("torch.cuda.FloatTensor")
    val = Bodies(args.val, args.gso, args.imagined)
    val_drawn = val.draw(np.random.default_rng(0), VAL_SAMPLES, val.moving_pairs)
    best = checked(val, refiner, glctx, val_drawn)
    report("step 0 val", best)
    if not args.train:
        return
    train, rng = Bodies(args.train, args.gso, args.imagined), np.random.default_rng(1)
    optimiser = torch.optim.Adam(refiner.model.parameters(), lr=args.lr)
    refiner.model.requires_grad_(True)
    seen, began, released, best_step = [], time.time(), best, 0
    for step in range(1, args.steps + 1):
        each, _, _ = losses(refiner, batch(train, refiner, glctx, train.draw(rng, BATCH, train.pairs)))
        optimiser.zero_grad()
        each.mean().backward()
        optimiser.step()
        seen.append(each.mean().item())
        if step % args.every == 0:
            result = checked(val, refiner, glctx, val_drawn)
            report(f"step {step} ({(time.time() - began) / step:.2f} s a step) train loss {np.mean(seen):.4f}, val", result)
            seen = []
            if result[0] < best[0]:
                best, best_step = result, step
                torch.save(refiner.model.state_dict(), args.out / "refiner_best.pt")
                print(f"step {step}: saved", flush=True)
            if step - best_step >= 3 * args.every:
                print(f"step {step}: val has not improved over the last three vals", flush=True)
                break
        if time.time() - began > 60 * args.minutes:
            print(f"step {step}: {args.minutes} minutes up", flush=True)
            break
    (args.out / "val_bins.json").write_text(json.dumps({"released": released[3], "best": best[3]}))
    if args.must_fall is not None and best[0] > args.must_fall * released[0]:
        raise SystemExit(f"best val loss {best[0]:.4f} did not fall below {args.must_fall} of the released refiner's {released[0]:.4f}")


if __name__ == "__main__":
    main()
