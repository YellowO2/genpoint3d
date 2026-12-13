import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss

from genpoint3d.data.clips import split, stream
from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, scored, seed_everything, summary, table
from genpoint3d.model.tracker.data import DEPTH, STRIDE, cached, cell_depth, clip_inputs, example, near, point_inputs, scene, starts_from
from genpoint3d.model.tracker.network import Tracker, carried, membership

INPUT, MODE = "true", "tracking"
VAL_ON = ("moving_seen",)
POINTS = 256
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP = 2e-4, 1e-4, 1.0, 100


CLIP = ("context", "patch_xyz", "frames", "xyz_map", "camera", "focal", "unit", "radius")
STARTS = ("frame_position", "frame_rotation", "last_move", "last_turn")


def run(net, batch, rollout=False):
    out = net.rollout(*(batch[k] for k in CLIP), batch["start_position"]) if rollout else net(*(batch[k] for k in CLIP + STARTS))
    return carried(out["rotation"], out["position"], batch["anchor"], batch["query_t"]), membership(out["window"], out["mask"], out["none"], batch["query_t"], batch["uv"]), out


def losses(paths, member, out, target, weight, slot_of, centres, rotations, boxes, boxed):
    S = out["position"].shape[2]
    member_loss = F.cross_entropy(member[0], slot_of)
    i = torch.nonzero(slot_of < S)[:, 0]
    path_loss = ((paths[0, :, i, slot_of[i]] - target[0][:, i]).norm(dim=-1) * weight[0][i]).mean()
    off = {k: (out[k][0] - centres[0]).norm(dim=-1).mean() / TRAJ_SCALE_DISP for k in ("predicted", "coarse", "position")}
    right = (member[0].argmax(-1) == slot_of).float().mean()
    box, true_box = out["box"][0][boxed].float(), boxes[boxed]
    box_loss = (box - true_box).abs().sum(-1).mean() + generalized_box_iou_loss(box, true_box, reduction="mean")
    turn_loss = (out["rotation"][0].float() - rotations).norm(dim=(-2, -1)).mean()
    loss = path_loss + member_loss + sum(off.values()) + turn_loss + box_loss
    return loss, (path_loss.item(), member_loss.item(), right.item(), *(x.item() for x in off.values()), turn_loss.item(), box_loss.item())


class Model:
    def __init__(self, cnn, fixed=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Tracker()
        self.net.load_cnn(cnn)
        self.net.to(self.device)
        self.fixed, self.own_poses = fixed, False
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=0.0 if fixed else WEIGHT_DECAY)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: min(1.0, (step + 1) / WARMUP))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, name):
        batch, target, weight, slot_of, centres, rotations, boxes, boxed = example(name, POINTS, self.device, self.fixed)
        if self.own_poses:
            with torch.no_grad(), self.autocast():
                own = run(self.net, batch, rollout=True)[2]
            batch |= {k: x[None] for k, x in starts_from(own["position"][0].float(), own["rotation"][0].float(), batch["start_position"][0]).items()}
        with self.autocast():
            paths, member, out = run(self.net, batch)
        loss, parts = losses(paths, member, out, target, weight, slot_of, centres, rotations, boxes, boxed)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP).item()
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.schedule.step()
        return (*parts, gradient)

    @torch.no_grad()
    def predict(self, clip):
        net, T = self.net, len(clip.frames)
        s = scene(clip.name, T)
        cells = np.load(s["frames_dir"] / f"{clip.name}{DEPTH}")[:T]
        if not np.allclose(cells, cell_depth(clip.depth, cells.shape[-1] * STRIDE), rtol=1e-5):
            raise ValueError(f"clip {clip.name}: the cache's depth is not the depth the harness gave")
        anchor, query_t = torch.from_numpy(clip.query_xyz).float(), torch.from_numpy(clip.query_t).long()
        pred = anchor[None].repeat(T, 1, 1)
        tracked = torch.nonzero(near(s, anchor, query_t))[:, 0]
        batch = clip_inputs(s, self.device) | point_inputs(s, anchor[tracked], query_t[tracked], torch.from_numpy(clip.query_xy).float()[tracked], self.device)
        with self.autocast():
            paths, member, _ = run(net, batch, rollout=True)
        slot = member[0].argmax(-1)
        on = slot < paths.shape[3]
        path = torch.zeros(T, len(tracked), 3, device=self.device)
        path[:, on] = paths[0, :, on, slot[on]]
        pred[:, tracked] = ((path * TRAJ_SCALE_DISP + batch["anchor"][0][None]) * s["unit"]).cpu()
        return pred[:clip.length].double().numpy(), np.ones((clip.length, len(anchor)), bool)


def val_number(entry):
    return mean([entry["summary"][name][0] for name in VAL_ON])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--cnn", required=True, help="TAPIP3D's CNN (genpoint3d/external/tapip3d/extract_finder.py)")
    p.add_argument("--train-clips", type=int)
    p.add_argument("--val-clips", type=int)
    p.add_argument("--overfit", help="one Kubric clip to train and val on, for the one-clip overfit")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--own-from", type=int, help="the step from which each frame starts from its own poses (post-training); by default the first val plateau")
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = [Path(args.data) / "kubric" / args.overfit] if args.overfit else [p for p in split(args.data, "train") if cached(p.name)][:args.train_clips]
    print(f"{len(train)} train clips with a cache", flush=True)
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model(args.cnn, fixed=bool(args.overfit))
    out.mkdir(parents=True)
    log = {"run": args.run, "steps": args.steps, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "own_from": args.own_from, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=args.steps)
    parts, started, best, own_from = [], time.time(), None, args.own_from
    for step, i in enumerate(order, 1):
        if step == own_from:
            model.own_poses = True
        parts.append(model.train_step(train[i].name))
        if step == 1:
            print(f"step 1 loss {np.round(parts[0], 4).tolist()}", flush=True)
        if step % args.eval_every:
            continue
        trained = time.time()
        per_clip = {clip.name: scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)}
        entry = {"step": step, "loss": np.mean(parts, 0).round(4).tolist(), "summary": summary(list(per_clip.values())), "clips": per_clip,
                 "train_s": trained - started, "val_s": time.time() - trained}
        log["evals"].append(entry)
        parts, started = [], time.time()
        if best is None or val_number(entry) > val_number(best):
            best = entry
            torch.save(model.net.state_dict(), out / "model.pt")
        log["best_step"] = best["step"]
        plateau = step - max(best["step"], own_from or 0) >= 3 * args.eval_every
        if plateau and own_from is None:
            own_from, plateau = step + 1, False
            log["own_from"] = own_from
            print(f"val plateau: post-training from step {own_from}", flush=True)
        if step == args.steps or plateau:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  loss path/member/member right/centre off pred/coarse/final/turn/box/gradient {entry['loss']}  val number {val_number(entry):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
