import argparse
import time

import numpy as np

from genpoint3d.harness.clips import split, stream
from genpoint3d.harness.run import SEED, scored, seed_everything
from genpoint3d.harness.score import summary, table
from genpoint3d.network import Model

POOL = 500


def validate(model, data, clips, label):
    started = time.time()
    per_clip = {clip.name: scored(model, clip, truth, "true", False) for clip, truth in stream(split(data, "val")[:clips], "true", "forecasting")}
    print(f"{label}: {clips} val clips in {time.time() - started:.0f} s\n" + table({label: summary(list(per_clip.values()))}))
    if model.tally.rows:
        print(model.tally.close(model.steps), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--val-clips", type=int, required=True)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--motion-weight", type=float, default=1.0)
    args = p.parse_args()
    seed_everything()
    model = Model()
    model.motion_weight = args.motion_weight
    validate(model, args.data, args.val_clips, "start")
    pool = split(args.data, "train")[:POOL]
    order = [pool[i] for i in np.random.default_rng(SEED).integers(len(pool), size=args.steps)]
    tracking, motion, started = [], [], time.time()
    for step, (clip, truth) in enumerate(stream(order, "true", "forecasting"), 1):
        model.train_step(clip, truth)
        tracking.append(model.last_losses[0])
        motion.append(model.last_losses[1])
        if step % args.log_every == 0:
            print(f"step {step}: tracking loss {np.mean(tracking[-args.log_every:]):.4f}, "
                  f"motion loss {np.mean(motion[-args.log_every:]):.5f}, {(time.time() - started) / step:.1f} s a step", flush=True)
    validate(model, args.data, args.val_clips, f"after {args.steps} steps")


if __name__ == "__main__":
    main()
