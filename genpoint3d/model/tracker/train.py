import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss

from genpoint3d.data.clips import split, stream
from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, scored, seed_everything, summary, table
from genpoint3d.model.tracker.data import DEPTH, STRIDE, cached, cell_depth, clip_inputs, collate, example, near, point_inputs, scene, starts_from
from genpoint3d.model.tracker.network import Tracker, carried, membership

INPUT, MODE = "true", "tracking"
VAL_ON = ("moving_seen",)
POINTS = 256
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP = 2e-4, 1e-4, 10.0, 100
GIOU_WEIGHT = 0.2
OWN_SHARE, POST_LR = 0.5, 0.1
WORKERS = 8


CLIP = ("context", "patch_xyz", "cnn", "xyz_map", "camera", "focal", "unit", "radius", "alive")
STARTS = ("frame_position", "frame_rotation", "last_move", "last_turn")


def run(net, batch, rollout=False):
    out = net.rollout(*(batch[k] for k in CLIP), batch["start_position"]) if rollout else net(*(batch[k] for k in CLIP + STARTS))
    return read_points(out, batch) + (out,)


def read_points(out, batch):
    return carried(out["rotation"], out["position"], batch["anchor"], batch["query_t"]), membership(out["window"], out["mask"], out["none"], batch["query_t"], batch["uv"])


def on(x, device):
    if isinstance(x, dict):
        return {k: on(v, device) for k, v in x.items()}
    return tuple(on(v, device) for v in x) if isinstance(x, tuple) else x.to(device, non_blocking=True)


class Examples(torch.utils.data.Dataset):
    def __init__(self, names, fixed):
        self.names, self.fixed = names, fixed

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return example(self.names[i], POINTS, "cpu", self.fixed)


def losses(paths, member, out, target, weight, slot_of, centres, rotations, boxes, boxed):
    S = out["position"].shape[2]
    member_loss = F.cross_entropy(member[0], slot_of)
    i = torch.nonzero(slot_of < S)[:, 0]
    path_loss = ((paths[0, :, i, slot_of[i]] - target[0][:, i]).norm(dim=-1) * weight[0][i]).mean()
    off = {k: (out[k][0] - centres[0]).norm(dim=-1).mean() / TRAJ_SCALE_DISP for k in ("predicted", "coarse", "position")}
    right = (member[0].argmax(-1) == slot_of).float().mean()
    box, true_box = out["box"][0][boxed].float(), boxes[boxed]
    box_loss = (box - true_box).abs().sum(-1).mean() + GIOU_WEIGHT * generalized_box_iou_loss(box, true_box, reduction="mean")
    turn_loss = (out["rotation"][0].float() - rotations).norm(dim=(-2, -1)).mean()
    loss = path_loss + member_loss + sum(off.values()) + turn_loss + box_loss
    return loss, (path_loss.item(), member_loss.item(), right.item(), *(x.item() for x in off.values()), turn_loss.item(), box_loss.item())


class Model:
    def __init__(self, fixed=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Tracker()
        self.net.to(self.device)
        self.fixed, self.own_poses = fixed, False

    def trains_for(self, steps):
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=0.0 if self.fixed else WEIGHT_DECAY, fused=self.device.type == "cuda")
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: min(1.0, (step + 1) / WARMUP) * (1 + math.cos(math.pi * step / steps)) / 2)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, examples):
        examples = [on(x, self.device) for x in examples]
        together = collate([batch for batch, *_ in examples])
        if self.own_poses:
            with torch.no_grad(), self.autocast():
                own = self.net.rollout(*(together[k] for k in CLIP), together["start_position"])
            starts = [starts_from(own["position"][b].float(), own["rotation"][b].float(), together["start_position"][b]) for b in range(len(examples))]
            mine = torch.rand(together["frame_position"].shape[:2], device=self.device) < OWN_SHARE
            for k in STARTS:
                x = together[k]
                together[k] = torch.where(mine.view(*mine.shape, *[1] * (x.dim() - 2)), torch.stack([s[k] for s in starts]).to(x.dtype), x)
        with self.autocast():
            out = self.net(*(together[k] for k in CLIP + STARTS))
        each = []
        for b, (batch, *labels) in enumerate(examples):
            S = batch["radius"].shape[1]
            mine = {k: x[b:b + 1, :, :S] for k, x in out.items() if k != "none"} | {"none": out["none"]}
            with self.autocast():
                paths, member = read_points(mine, batch)
            each.append(losses(paths, member, mine, *labels))
        loss = sum(loss for loss, _ in each) / len(each)
        parts = np.mean([parts for _, parts in each], 0).tolist()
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
    p.add_argument("--train-clips", type=int)
    p.add_argument("--val-clips", type=int)
    p.add_argument("--overfit", help="one Kubric clip to train and val on, for the one-clip overfit")
    p.add_argument("--train-for", type=int, required=True, help="clips seen in all; the learning rate decays to zero over them")
    p.add_argument("--clips", type=int, default=1, help="clips per step")
    p.add_argument("--init", help="a model.pt to start from (warm start)")
    p.add_argument("--own-from", type=int, help="clips seen before each frame starts from its own poses (post-training); by default the first val plateau")
    p.add_argument("--eval-every", type=int, required=True, help="clips seen between vals")
    args = p.parse_args()
    steps, eval_every = args.train_for // args.clips, args.eval_every // args.clips
    if steps * args.clips != args.train_for or eval_every * args.clips != args.eval_every:
        raise SystemExit("--train-for and --eval-every must be whole numbers of steps (multiples of --clips)")
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = [Path(args.data) / "kubric" / args.overfit] if args.overfit else [p for p in split(args.data, "train") if cached(p.name)][:args.train_clips]
    print(f"{len(train)} train clips with a cache", flush=True)
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model(fixed=bool(args.overfit))
    model.trains_for(steps)
    if args.init:
        model.net.load_state_dict(torch.load(args.init, map_location=model.device))
    out.mkdir(parents=True)
    own_from = None if args.own_from is None else -(-args.own_from // args.clips)
    log = {"run": args.run, "train_for": args.train_for, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "clips_per_step": args.clips, "init": args.init, "own_from": own_from, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=args.train_for).tolist()
    loader = torch.utils.data.DataLoader(Examples([p.name for p in train], model.fixed), batch_size=args.clips, sampler=order, collate_fn=list,
                                         num_workers=WORKERS, persistent_workers=True, pin_memory=True)
    parts, started, best, waited, busy, ready = [], time.time(), None, 0.0, [], time.time()
    for step, examples in enumerate(loader, 1):
        waited += time.time() - ready
        if step == own_from:
            model.own_poses = True
            model.schedule.base_lrs = [lr * POST_LR for lr in model.schedule.base_lrs]
        parts.append(model.train_step(examples))
        if model.device.type == "cuda" and step % 10 == 0:
            busy.append(torch.cuda.utilization())
        ready = time.time()
        if step == 1:
            print(f"step 1 loss {np.round(parts[0], 4).tolist()}", flush=True)
        if step % eval_every:
            continue
        trained = time.time()
        per_clip = {clip.name: scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)}
        on_train = summary([scored(model, clip, truth, INPUT, False) for clip, truth in stream(train[:len(val)], INPUT, MODE)])
        entry = {"step": step, "clips_seen": step * args.clips, "loss": np.mean(parts, 0).round(4).tolist(), "summary": summary(list(per_clip.values())), "train_summary": on_train, "clips": per_clip,
                 "train_s": trained - started, "data_wait_s": waited, "val_s": time.time() - trained,
                 "gradient_p90": float(np.percentile([x[-1] for x in parts], 90)), "clipped": float(np.mean([x[-1] > GRAD_CLIP for x in parts])),
                 "gpu_busy": float(np.mean(busy)) if busy else None, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if busy else None}
        log["evals"].append(entry)
        parts, started, waited, busy = [], time.time(), 0.0, []
        if best is None or val_number(entry) > val_number(best):
            best = entry
            torch.save(model.net.state_dict(), out / "model.pt")
        log["best_step"] = best["step"]
        plateau = not args.overfit and step - max(best["step"], own_from or 0) >= 3 * eval_every
        if plateau and own_from is None:
            own_from, plateau = step + 1, False
            log["own_from"] = own_from
            print(f"val plateau: post-training from step {own_from}", flush=True)
        if step == steps or plateau:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  clips seen {step * args.clips}  learning rate {model.schedule.get_last_lr()[0]:.2e}  gradient p90 {entry['gradient_p90']:.2f}, clipped {entry['clipped']:.0%}  loss path/member/member right/centre off pred/coarse/final/turn/box/gradient {entry['loss']}  val number {val_number(entry):.4f}  same on train clips {mean([on_train[k][0] for k in VAL_ON]):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s  data wait {waited:.0f} s  gpu busy {entry['gpu_busy']}%  peak {entry['gpu_peak_gb']} GB\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
