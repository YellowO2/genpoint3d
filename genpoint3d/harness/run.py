import argparse
import importlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from genpoint3d.harness.clips import split, stream
from genpoint3d.harness.score import gaps, paired, score, summary, table

SEED = 0
STEPS = 2000
EVAL_EVERY = 200
OUTPUTS = Path("outputs")


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def build(module):
    return importlib.import_module(module).Model()


def predicted(model, clip):
    pred = model.predict(clip)
    if pred.shape[0] != clip.length:
        raise ValueError(f"{clip.name}: {pred.shape[0]} frames answered, {clip.length} asked")
    return pred


def reference_log(ref, train_clips):
    if ref == "none":
        return {}
    for path in (OUTPUTS / ref / "log.json", Path("runs") / f"{ref}.json"):
        if path.exists():
            log = json.loads(path.read_text())
            if (log["steps"], log["eval_every"], log["train_clips"]) != (STEPS, EVAL_EVERY, train_clips):
                raise SystemExit(f"{ref} ran {log['steps']} steps, val every {log['eval_every']}, on {log['train_clips']} train clips")
            return {e["step"]: e for e in log["evals"]}
    raise SystemExit(f"no log for the reference run {ref}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--train-clips", type=int)
    args = p.parse_args()
    out = OUTPUTS / args.run
    if out.exists():
        raise SystemExit(f"{out} exists: name the run anew")
    refs = reference_log(args.ref, args.train_clips)
    seed_everything()
    model = build(args.model)
    out.mkdir(parents=True)
    log = {"run": args.run, "model": args.model, "ref": args.ref, "steps": STEPS, "eval_every": EVAL_EVERY,
           "train_clips": args.train_clips, "evals": []}
    pool = split(args.data, "train")[: args.train_clips]
    order = [pool[i] for i in np.random.default_rng(SEED).integers(len(pool), size=STEPS)]
    losses = []
    started = time.time()
    for step, (clip, truth) in enumerate(stream(order), 1):
        losses.append(float(model.train_step(clip, truth)))
        if step % EVAL_EVERY:
            continue
        trained = time.time()
        per_clip = {clip.name: score(predicted(model, clip), truth) for clip, truth in stream(split(args.data, "val"))}
        entry = {"step": step, "loss": float(np.mean(losses)), "summary": summary(list(per_clip.values())), "clips": per_clip,
                 "train_s": trained - started, "val_s": time.time() - trained}
        started = time.time()
        losses = []
        log["evals"].append(entry)
        (out / "log.json").write_text(json.dumps(log))
        torch.save(model.state_dict(), out / "model.pt")
        print(f"step {step}  loss {entry['loss']:.4f}  train {entry['train_s']:.0f} s  val {entry['val_s']:.0f} s\n" + table({args.run: entry["summary"]}), flush=True)
        if args.ref != "none":
            if step not in refs:
                raise SystemExit(f"{args.ref} has no val score at step {step}")
            print(gaps({f"minus {args.ref}, paired": paired(per_clip, refs[step]["clips"])}), flush=True)


if __name__ == "__main__":
    main()
