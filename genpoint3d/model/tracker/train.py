import argparse
import json
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from genpoint3d.data.clips import split, stream
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, scored, seed_everything, summary, table
from genpoint3d.model.tracker.data import (DEPTH, cell_depth, clip_inputs, example, near, point_inputs, scene)
from genpoint3d.model.tracker.fine import STRIDE
from genpoint3d.model.tracker.network import Tracker

INPUT, MODE = "true", "tracking"
VAL_ON = ("static", "moving_seen", "moving_hidden")
POINTS, ROUNDS = 256, 1
WINDOW, OVERLAP = 16, 4
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP, EMA = 2e-4, 1e-4, 20.0, 100, 0.999
FEAT_DIM = 384


def windows(T):
    if WINDOW >= T:
        return [(0, T)]
    starts = list(range(0, T - WINDOW, WINDOW - OVERLAP)) + [T - WINDOW]
    return [(s, s + WINDOW) for s in starts]


def rounds(net, batch, fine_map):
    B, N = batch["anchor"].shape[:2]
    T = batch["context"].shape[1]
    x = batch["anchor"].new_zeros(B, T, N, 3)
    outputs, done = [], 0
    for start, end in windows(T):
        if start:
            x = torch.cat([x[:, :done], x[:, done - 1:done].expand(-1, T - done, -1, -1)], 1)
        for _ in range(ROUNDS):
            path = x[:, start:end].detach() + net(x.detach(), fine_map=fine_map, start=start, end=end, **batch).float()
            x = torch.cat([x[:, :start], path, x[:, end:]], 1)
            outputs.append((start, end, path))
        done = end
    return x, outputs


class Model:
    def __init__(self, init=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Tracker(feat_dim=FEAT_DIM).to(self.device)
        if init:
            old = torch.load(init, map_location="cpu", weights_only=False)
            old = old["model"] if isinstance(old, dict) else old.average.module.state_dict()
            own = self.net.state_dict()
            same = {k: v for k, v in old.items() if k in own and own[k].shape == v.shape}
            self.net.load_state_dict(same, strict=False)
            print(f"started from {init}: {len(same)} of {len(own)} weights; new: {[k for k in own if k not in same]}", flush=True)
        self.average = AveragedModel(self.net, multi_avg_fn=get_ema_multi_avg_fn(EMA))
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: min(1.0, (step + 1) / WARMUP))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, name):
        frames, batch, target, weight = example(name, POINTS, self.device)
        with self.autocast():
            fine_map = self.net.fine.encode(frames).requires_grad_(True)
            _, outputs = rounds(self.net, batch, fine_map)
        loss = sum(((path - target[:, start:end]).norm(dim=-1) * weight[:, None]).mean() for start, end, path in outputs) / len(outputs)
        loss.backward()
        with self.autocast():
            self.net.fine.replay(frames, fine_map)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP)
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.schedule.step()
        self.average.update_parameters(self.net)
        return loss.item()

    @torch.no_grad()
    def predict(self, clip):
        net, T = self.average.module, len(clip.frames)
        s = scene(clip.name, T)
        cells = np.load(s["frames_dir"] / f"{clip.name}{DEPTH}")[:T]
        if not np.allclose(cells, cell_depth(clip.depth, cells.shape[-1] * STRIDE), rtol=1e-5):
            raise ValueError(f"clip {clip.name}: the cache's depth is not the depth the harness gave")
        anchor, query_t = torch.from_numpy(clip.query_xyz).float(), torch.from_numpy(clip.query_t).long()
        query_uv = torch.from_numpy(clip.query_xy).float()
        pred = anchor[None].repeat(T, 1, 1)
        tracked = torch.nonzero(near(s, anchor, query_t))[:, 0]
        frames, per_clip = clip_inputs(s, self.device)
        with self.autocast():
            fine_map = net.fine.encode(frames)
            for part in tracked[torch.randperm(len(tracked), generator=torch.Generator().manual_seed(SEED))].split(POINTS):
                batch = {**per_clip, **point_inputs(s, anchor[part], query_t[part], query_uv[part], self.device)}
                x, _ = rounds(net, batch, fine_map)
                pred[:, part] = (net.positions(x, batch["anchor"]) * s["unit"])[0].cpu()
        return pred[:clip.length].double().numpy(), np.ones((clip.length, len(anchor)), bool)


def val_number(entry):
    return mean([entry["summary"][name][0] for name in VAL_ON])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--init", help="a week14 checkpoint or a tracker model.pt to start from, by weight name and shape")
    p.add_argument("--train-clips", type=int)
    p.add_argument("--val-clips", type=int)
    p.add_argument("--overfit", action="store_true", help="val on the train clips")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = split(args.data, "train")[:args.train_clips]
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model(args.init)
    out.mkdir(parents=True)
    log = {"run": args.run, "init": args.init, "steps": args.steps, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=args.steps)
    losses, started, best = [], time.time(), None
    for step, i in enumerate(order, 1):
        losses.append(model.train_step(train[i].name))
        if step % args.eval_every:
            continue
        trained = time.time()
        per_clip = {clip.name: scored(model, clip, truth, INPUT, False) for clip, truth in stream(val, INPUT, MODE)}
        entry = {"step": step, "loss": float(np.mean(losses)), "summary": summary(list(per_clip.values())), "clips": per_clip,
                 "train_s": trained - started, "val_s": time.time() - trained}
        log["evals"].append(entry)
        losses, started = [], time.time()
        if best is None or val_number(entry) > val_number(best):
            best = entry
            torch.save(model, out / "model.pt")
        log["best_step"] = best["step"]
        if step == args.steps or step - best["step"] >= 3 * args.eval_every:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  loss {entry['loss']:.4f}  val number {val_number(entry):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
