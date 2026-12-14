import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from genpoint3d.data.clips import split, stream
from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, scored, seed_everything, summary, table
from genpoint3d.model.tracker.data import DEPTH, STRIDE, cached, cell_depth, clip_inputs, collate, example, near, point_inputs, scene, starts_from
from genpoint3d.model.tracker.network import GRID, Tracker, carried, crop, membership

INPUT, MODE = "true", "tracking"
VAL_ON = ("moving_seen",)
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP = 2e-4, 1e-4, 10.0, 0.03
GIOU_WEIGHT = 0.2
FOCAL_WEIGHT, DICE_WEIGHT = 20.0, 1.0
MATCH_WEIGHT = 1.0
POST_LR = 0.1
WORKERS = 8


CLIP = ("context", "patch_xyz", "cnn", "xyz_map", "camera", "focal", "unit", "radius", "alive", "shape", "shape_noise")
STARTS = ("frame_position", "frame_rotation", "last_move", "last_turn")


def run(net, batch, rollout=False):
    out = net.rollout(*(batch[k] for k in CLIP), batch["start_position"]) if rollout else net(*(batch[k] for k in CLIP + STARTS))
    return read_points(out, batch) + (out,)


def read_points(out, batch):
    return carried(out["rotation"], out["position"], batch["anchor"], batch["query_t"]), membership(out["window"], out["mask"], batch["query_t"], batch["uv"])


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
        return example(self.names[i], self.fixed)


def losses(out, radius, centres, rotations, boxes, boxed, truth):
    truth = crop(truth.float(), out["window"][0].float(), GRID).diagonal(dim1=1, dim2=3).transpose(1, 2)
    mask = out["mask"][0].flatten(-2).float()
    focal = sigmoid_focal_loss(mask, truth, reduction="mean")
    p = mask.sigmoid()
    dice = (1 - (2 * (p * truth).sum(-1) + 1) / (p.sum(-1) + truth.sum(-1) + 1)).mean()
    said, true = mask > 0, truth > 0.5
    mask_iou = (said & true).sum() / (said | true).sum().clamp_min(1)
    stages = [out["predicted"][0], out["coarse"][0], *out["rounds_position"][0].unbind(2)]
    off = [((p.float() - centres[0]).norm(dim=-1) / radius).mean() for p in stages]
    box, true_box = out["box"][0][boxed].float(), boxes[boxed]
    box_loss = (box - true_box).abs().sum(-1).mean() + GIOU_WEIGHT * generalized_box_iou_loss(box, true_box, reduction="mean")
    turn_loss = (out["rounds_rotation"][0].float() - rotations[:, :, None]).norm(dim=(-2, -1)).mean((0, 1)).sum()
    match = match_loss(out, radius, centres[0], rotations, true)
    loss = FOCAL_WEIGHT * focal + DICE_WEIGHT * dice + sum(off) + turn_loss + box_loss + MATCH_WEIGHT * sum(match) / len(match)
    return loss, (focal.item(), dice.item(), mask_iou.item(), *(x.item() for x in off), turn_loss.item(), box_loss.item(), *(x.item() for x in match))


def match_loss(out, radius, centres, rotations, on_object):
    T = len(centres)
    at = torch.arange(T, device=centres.device)

    def in_object(xyz, t):
        return torch.einsum("tsji,tsnj->tsni", rotations[t], xyz.float() - centres[t][:, :, None]) / radius[:, None, None]
    now = in_object(out["cell_xyz"][0], at)
    errors = []
    for r, then in enumerate(((at - 1).clamp_min(0), torch.zeros_like(at))):
        use = on_object & out["matched_found"][0][:, :, r] & (at > 0)[:, None, None]
        errors.append(((in_object(out["matched"][0][:, :, r], then) - now).abs().sum(-1) * use).sum() / use.sum().clamp_min(1))
    return errors


class Model:
    def __init__(self, fixed=False, compiled=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Tracker()
        if compiled:
            self.net.compile_blocks()
        self.net.to(self.device)
        self.fixed = fixed

    def trains_for(self, pre, post):
        def stage(step, steps):
            return min(1.0, (step + 1) / max(1.0, WARMUP * steps)) * (1 + math.cos(math.pi * step / max(1, steps))) / 2
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=0.0 if self.fixed else WEIGHT_DECAY, fused=self.device.type == "cuda")
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: stage(step, pre) if step < pre else POST_LR * stage(step - pre, post))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, examples, own_share):
        examples = [on(x, self.device) for x in examples]
        together = collate([batch for batch, *_ in examples])
        if own_share:
            with torch.no_grad(), self.autocast():
                own = self.net.rollout(*(together[k] for k in CLIP), together["start_position"])
            starts = [starts_from(own["position"][b].float(), own["rotation"][b].float(), together["start_position"][b]) for b in range(len(examples))]
            mine = torch.rand(together["frame_position"].shape[:2], device=self.device) < own_share
            for k in STARTS:
                x = together[k]
                together[k] = torch.where(mine.view(*mine.shape, *[1] * (x.dim() - 2)), torch.stack([s[k] for s in starts]).to(x.dtype), x)
        with self.autocast():
            out = self.net(*(together[k] for k in CLIP + STARTS))
        each = []
        for b, (batch, *labels) in enumerate(examples):
            S = batch["radius"].shape[1]
            each.append(losses({k: x[b:b + 1, :, :S] for k, x in out.items()}, batch["radius"][0], *labels))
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
    p.add_argument("--compile", action="store_true", help="torch.compile each block (torch 2.15 on the laptop; NSCC's torch 2.11 fails in the backward pass)")
    p.add_argument("--overfit", help="one Kubric clip to train and val on, for the one-clip overfit")
    p.add_argument("--train-for", type=int, required=True, help="clips seen in pre-training (each frame from the true pose plus noise); the learning rate warms up and decays to zero over them")
    p.add_argument("--post-for", type=int, required=True, help="clips seen in post-training after it: the share of frames from its own poses rises from 0 to 1, at a tenth of the learning rate, with its own warmup and decay")
    p.add_argument("--clips", type=int, default=1, help="clips per step")
    p.add_argument("--init", help="a model.pt to start from (warm start)")
    p.add_argument("--eval-every", type=int, required=True, help="clips seen between vals")
    args = p.parse_args()
    pre, post, eval_every = args.train_for // args.clips, args.post_for // args.clips, args.eval_every // args.clips
    if (pre * args.clips, post * args.clips, eval_every * args.clips) != (args.train_for, args.post_for, args.eval_every):
        raise SystemExit("--train-for, --post-for and --eval-every must be whole numbers of steps (multiples of --clips)")
    steps = pre + post
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = [Path(args.data) / "kubric" / args.overfit] if args.overfit else [p for p in split(args.data, "train") if cached(p.name)][:args.train_clips]
    print(f"{len(train)} train clips with a cache", flush=True)
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model(fixed=bool(args.overfit), compiled=args.compile)
    model.trains_for(pre, post)
    if args.init:
        loaded = model.net.load_state_dict({k: x for k, x in torch.load(args.init, map_location=model.device).items() if k != "none"}, strict=False)
        if loaded.unexpected_keys:
            raise SystemExit(f"--init has weights this model does not: {loaded.unexpected_keys}")
        print(f"warm start from {args.init}; new parts start fresh: {loaded.missing_keys}", flush=True)
    out.mkdir(parents=True)
    log = {"run": args.run, "train_for": args.train_for, "post_for": args.post_for, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "clips_per_step": args.clips, "init": args.init, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=steps * args.clips).tolist()
    loader = torch.utils.data.DataLoader(Examples([p.name for p in train], model.fixed), batch_size=args.clips, sampler=order, collate_fn=list,
                                         num_workers=WORKERS, persistent_workers=True, pin_memory=True)
    parts, started, best, waited, busy, ready = [], time.time(), None, 0.0, [], time.time()
    for step, examples in enumerate(loader, 1):
        waited += time.time() - ready
        parts.append(model.train_step(examples, (step - pre) / post if step > pre else 0.0))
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
        if step == steps:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  clips seen {step * args.clips}  learning rate {model.schedule.get_last_lr()[0]:.2e}  gradient p90 {entry['gradient_p90']:.2f}, clipped {entry['clipped']:.0%}  loss mask focal/dice/iou/centre off pred/coarse/round 1/round 2/turn/box/match before/match first/gradient {entry['loss']}  val number {val_number(entry):.4f}  same on train clips {mean([on_train[k][0] for k in VAL_ON]):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s  data wait {waited:.0f} s  gpu busy {entry['gpu_busy']}%  peak {entry['gpu_peak_gb']} GB\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
