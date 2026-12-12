import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from genpoint3d.data.clips import split, stream
from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.evaluate.score import OUTPUTS, SEED, mean, scored, seed_everything, summary, table
from genpoint3d.model.tracker.data import DEPTH, STRIDE, cached, cell_depth, clip_inputs, example, near, point_inputs, scene
from genpoint3d.model.tracker.network import Slots

INPUT, MODE = "true", "tracking"
VAL_ON = ("moving_seen",)
POINTS = 256
WINDOW, OVERLAP = 16, 4
LR, WEIGHT_DECAY, GRAD_CLIP, WARMUP = 2e-4, 1e-4, 20.0, 100


def windows(T):
    if not 0 <= OVERLAP < WINDOW:
        raise ValueError(f"windows need 0 <= overlap < window, got {OVERLAP} and {WINDOW}")
    if WINDOW >= T:
        return [(0, T)]
    starts = list(range(0, T - WINDOW, WINDOW - OVERLAP)) + [T - WINDOW]
    return [(s, s + WINDOW) for s in starts]


def run(net, batch):
    return net(batch["context"], batch["patch_xyz"], batch["id_card"], batch["anchor"], batch["query_t"], windows(batch["context"].shape[1]))


def matched(paths, member, target, weight, segment):
    objects = segment[segment > 0].unique()
    log_member = member[0].log_softmax(-1)
    error = ((paths[0] - target[0][:, :, None]).norm(dim=-1).mean(0) * weight[0][:, None])
    of = segment[:, None] == objects[None]
    count = of.sum(0).clamp_min(1)
    cost = -(log_member[:, :-1].T @ of.float()) / count + (error.T @ of.float()) / count
    slots, chosen = linear_sum_assignment(cost.detach().cpu().numpy())
    return objects[torch.from_numpy(chosen).to(segment.device)], torch.from_numpy(slots).to(segment.device)


def losses(paths, member, objectness, centres, target, weight, segment, centre):
    objects, slots = matched(paths, member, target, weight, segment)
    S = objectness.shape[1]
    slot_of = torch.full_like(segment, S)
    for o, s in zip(objects.tolist(), slots.tolist()):
        slot_of[segment == o] = s
    on = slot_of < S
    member_loss = F.cross_entropy(member[0], slot_of)
    i = torch.nonzero(on)[:, 0]
    path_loss = ((paths[0, :, i, slot_of[i]] - target[0][:, i]).norm(dim=-1) * weight[0][i]).mean() if len(i) else paths.sum() * 0
    is_object = torch.zeros(S, device=segment.device)
    is_object[slots] = 1.0
    object_loss = F.binary_cross_entropy_with_logits(objectness[0], is_object)
    centre_loss = (centres[0, :, slot_of[i]] - centre[0][:, i]).norm(dim=-1).mean() if len(i) else centres.sum() * 0
    right = (member[0].argmax(-1) == slot_of).float().mean()
    return path_loss + member_loss + object_loss + centre_loss, (path_loss.item(), member_loss.item(), object_loss.item(), centre_loss.item(), right.item())


class Model:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Slots().to(self.device)
        self.optimiser = torch.optim.AdamW(self.net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimiser, lambda step: min(1.0, (step + 1) / WARMUP))

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train_step(self, name):
        batch, target, weight, segment, centre = example(name, POINTS, self.device)
        with self.autocast():
            paths, member, objectness, centres = run(self.net, batch)
        loss, parts = losses(paths, member, objectness, centres, target, weight, segment, centre)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP)
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.schedule.step()
        return parts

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
            paths, member, _, _ = run(net, batch)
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
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    seed_everything()
    train = [Path(args.data) / "kubric" / args.overfit] if args.overfit else [p for p in split(args.data, "train") if cached(p.name)][:args.train_clips]
    print(f"{len(train)} train clips with a cache", flush=True)
    val = train if args.overfit else split(args.data, "val")[:args.val_clips]
    model = Model()
    out.mkdir(parents=True)
    log = {"run": args.run, "window": WINDOW, "overlap": OVERLAP, "steps": args.steps, "eval_every": args.eval_every, "train_clips": len(train),
           "overfit": args.overfit, "train_input": INPUT, "input": INPUT, "mode": MODE, "evals": []}
    order = np.random.default_rng(SEED).integers(len(train), size=args.steps)
    parts, started, best = [], time.time(), None
    for step, i in enumerate(order, 1):
        parts.append(model.train_step(train[i].name))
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
        if step == args.steps or step - best["step"] >= 3 * args.eval_every:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  loss path/member/object/centre/member right {entry['loss']}  val number {val_number(entry):.4f}  train {entry['train_s']:.0f} s  "
              f"val {entry['val_s']:.0f} s\n" + table({args.run: entry["summary"]}), flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
