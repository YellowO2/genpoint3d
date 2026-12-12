import argparse
import importlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from genpoint3d.harness.clips import MODES, check_inputs, split, stream
from genpoint3d.harness.score import INPUTS, gaps, mean, paired, score, summary, table, unscored_line

SEED = 0
STEPS = 2000
EVAL_EVERY = 200
PATIENCE = 3
VAL_ON = ("static", "moving_seen", "moving_hidden")
OUTPUTS = Path("outputs")
TRAIN_INPUT = "true"


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def build(module):
    return importlib.import_module(module).Model()


def predicted(model, clip):
    pred, visible = model.predict(clip)
    if pred.shape[0] != clip.length or visible.shape != pred.shape[:2]:
        raise ValueError(f"{clip.name}: {pred.shape} tracks and {visible.shape} visibility answered, {clip.length} frames asked")
    return pred, visible


def scored(model, clip, truth, setting, with_official):
    return score(*predicted(model, clip), clip.world_to_cam, truth, setting, with_official)


def val_number(entry):
    return mean([entry["summary"][name][0] for name in VAL_ON])


def reference_log(ref, train_clips, setting, mode):
    if ref == "none":
        return {}
    log = json.loads((OUTPUTS / ref / "log.json").read_text())
    if (log["steps"], log["eval_every"], log["train_clips"], log["input"], log["mode"]) != (
            STEPS, EVAL_EVERY, train_clips, setting, mode):
        raise SystemExit(f"{ref} ran {log['steps']} steps, val every {log['eval_every']}, on {log['train_clips']} "
                         f"train clips, val on {log['input']} inputs in {log['mode']} mode")
    return {e["step"]: e for e in log["evals"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--train-clips", type=int)
    p.add_argument("--clips", default="kubric")
    p.add_argument("--guard")
    p.add_argument("--guard-clips", type=int)
    p.add_argument("--input", required=True, choices=INPUTS)
    p.add_argument("--mode", required=True, choices=MODES)
    args = p.parse_args()
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    refs = reference_log(args.ref, args.train_clips, args.input, args.mode)
    seed_everything()
    model = build(args.model)
    out.mkdir(parents=True)
    log = {"run": args.run, "model": args.model, "ref": args.ref, "steps": STEPS, "eval_every": EVAL_EVERY,
           "train_clips": args.train_clips, "clips": args.clips, "guard": args.guard, "guard_clips": args.guard_clips,
           "train_input": TRAIN_INPUT, "input": args.input, "mode": args.mode, "evals": []}
    pool = split(args.data, "train", args.clips)[: args.train_clips]
    val = split(args.data, "val", args.clips)
    guard = split(args.data, "val", args.guard)[: args.guard_clips] if args.guard else []
    if not pool or not val or (args.guard and not guard):
        raise SystemExit(f"{len(pool)} train, {len(val)} val and {len(guard)} guard clips found in {args.data}")
    print(f"{len(pool)} train and {len(val)} val clips of {args.clips}, {len(guard)} guard clips of {args.guard}", flush=True)
    order = [pool[i] for i in np.random.default_rng(SEED).integers(len(pool), size=STEPS)]
    check_inputs(val + guard, args.input, args.mode)
    losses = []
    started, best = time.time(), None
    for step, (clip, truth) in enumerate(stream(order, TRAIN_INPUT, args.mode), 1):
        losses.append(float(model.train_step(clip, truth)))
        if step % EVAL_EVERY:
            continue
        trained = time.time()
        per_clip = {clip.name: scored(model, clip, truth, args.input, False) for clip, truth in stream(val, args.input, args.mode)}
        on_guard = {clip.name: scored(model, clip, truth, args.input, False) for clip, truth in stream(guard, args.input, args.mode)}
        entry = {"step": step, "loss": float(np.mean(losses)), "summary": summary(list(per_clip.values())), "clips": per_clip,
                 "train_s": trained - started, "val_s": time.time() - trained}
        if guard:
            entry["guard"] = {"summary": summary(list(on_guard.values())), "clips": on_guard}
        started = time.time()
        losses = []
        log["evals"].append(entry)
        if best is None or val_number(entry) > val_number(best):
            best = entry
            torch.save(model, out / "model.pt")
        log["best_step"] = best["step"]
        if step == STEPS or step - best["step"] >= PATIENCE * EVAL_EVERY:
            log["stopped"] = step
        (out / "log.json").write_text(json.dumps(log))
        print(f"step {step}  loss {entry['loss']:.4f}  val number {val_number(entry):.4f}  train {entry['train_s']:.0f} s  val {entry['val_s']:.0f} s  "
              f"trained on {TRAIN_INPUT} inputs, val on {args.input} inputs, {args.mode} mode\n" + table({args.run: entry["summary"]}), flush=True)
        if guard:
            print(table({f"{args.run}, guard: {args.guard} val": entry["guard"]["summary"]}), flush=True)
        if step == EVAL_EVERY:
            print(unscored_line(per_clip.values()), flush=True)
        if refs:
            at = step if step in refs else max(refs.values(), key=val_number)["step"]
            print(gaps({f"minus {args.ref} at step {at}, paired, {args.input} inputs, {args.mode} mode": paired(per_clip, refs[at]["clips"])}),
                  flush=True)
        if "stopped" in log:
            print(f"stopped at step {step}: best val {val_number(best):.4f} at step {best['step']} kept in {out / 'model.pt'}", flush=True)
            break


if __name__ == "__main__":
    main()
