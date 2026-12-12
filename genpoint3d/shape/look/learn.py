"""Step 3 look: teach the look on Kubric clips one step from the true state, and check its pose error on seen frames."""

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from genpoint3d.shape.learn.LearnSettings import LearnSettings
from genpoint3d.shape.learn.main import learn
from genpoint3d.shape.learn.StageExamples import StageExamples
from genpoint3d.shape.load_stage import load_stage
from genpoint3d.shape.look.LookExamples import LookExamples
from genpoint3d.shape.look.rollout import clip_arrays
from genpoint3d.shape.look.main import attach, look_conditions, look_losses, look_start, looked, turn_distance
from genpoint3d.shape.ShapeLayers import ShapeLayers
from genpoint3d.shape.tools.cubes import GRID

SEED, VAL_SEED, CHECK_SEED, VAL_ITEMS, CHECK_ITEMS = 42, 1234, 7, 64, 256
WRONG_DEG = 30.0


def spread(items, count):
    return [items[i] for i in np.linspace(0, len(items) - 1, min(count, len(items))).astype(int)]


def seen_only(items):
    return [item for item in items if clip_arrays(item[0])["seen"][item[2], item[1]]]


@torch.no_grad()
def check(layers, folders, gso, error, first_sight, batch, workers):
    device = next(layers.decoder.parameters()).device
    examples = LookExamples(folders, gso, error, seed=CHECK_SEED)
    examples.items = spread(seen_only(examples.items), CHECK_ITEMS)
    generator = torch.Generator(device).manual_seed(CHECK_SEED)
    rows = {"turn_before": [], "turn_after": [], "move_before": [], "move_after": [], "moving": []}
    for i, b in enumerate(DataLoader(examples, batch_size=batch, num_workers=workers)):
        _, out = looked(layers, *look_start(layers.encode(b["target"].to(device)), generator), look_conditions(layers, b, device, first_sight))
        turn, move, cm = b["turn"].to(device), b["move"].to(device), b["side"].to(device) / GRID * 100
        rows["turn_before"] += torch.rad2deg(turn_distance(torch.eye(3, device=device).expand_as(turn), turn)).tolist()
        rows["turn_after"] += torch.rad2deg(turn_distance(out["turn"], turn)).tolist()
        rows["move_before"] += (move.norm(dim=-1) * cm).tolist()
        rows["move_after"] += ((out["move"] - move).norm(dim=-1) * cm).tolist()
        rows["moving"] += [bool(clip_arrays(f)["moving"][k]) for f, k, *_ in examples.items[i * batch:(i + 1) * batch]]
    rows = {k: np.array(v) for k, v in rows.items()}
    summary = {}
    for subset, keep in (("all", np.ones(len(rows["moving"]), bool)), ("moving", rows["moving"])):
        summary[subset] = {"body-frames": int(keep.sum())} | {
            f"{k} median": float(np.median(rows[k][keep])) for k in ("turn_before", "turn_after", "move_before", "move_after")} | {
            f"share over {WRONG_DEG:.0f} deg {k}": float((rows[k][keep] > WRONG_DEG).mean()) for k in ("turn_before", "turn_after")}
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["learn", "check"])
    p.add_argument("--weights", required=True, help="3D-Fixer's weights folder")
    p.add_argument("--gso", required=True)
    p.add_argument("--clips", required=True, type=Path, help="folder of clips written by look.prep")
    p.add_argument("--train", nargs="*", default=[], help="clip names to teach on")
    p.add_argument("--val", nargs="+", required=True, help="clip names held out")
    p.add_argument("--find", nargs="*", default=[], help="folders of Kubric body examples with their frame (_view), kept as find samples")
    p.add_argument("--find-share", type=float, default=0.25)
    p.add_argument("--start", required=True, help="the taught fine stage the look begins from")
    p.add_argument("--look", help="a taught look to check; none: the look as it begins")
    p.add_argument("--first-sight", action="store_true", help="add the first sight's crop tokens beside the new crop tokens")
    p.add_argument("--sees-latent", action="store_true", help="feed the noised shape into the trainable branch too")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--rate", type=float, default=1e-5)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    layers = ShapeLayers(args.weights, image=True).cuda()
    load_stage(layers, args.start, False)
    attach(layers, args.first_sight, args.sees_latent)
    val = [args.clips / name for name in args.val]
    if args.mode == "learn":
        layers.checkpointed()
        find = StageExamples(sorted(f for folder in args.find for f in Path(folder).glob("*.npz")), "fine", args.gso, True) if args.find else None
        train = LookExamples([args.clips / name for name in args.train], args.gso, "mixed", find=find, find_share=args.find_share)
        val_examples = LookExamples(val, args.gso, "mixed", seed=VAL_SEED)
        val_examples.items = spread(val_examples.items, VAL_ITEMS)
        logging.info("look: %d train body-frames, %d find bodies, %d val body-frames, first sight %s", len(train), len(find or []), len(val_examples), args.first_sight)
        settings = LearnSettings("fine", args.steps, args.batch, args.rate, args.every, args.save_every, args.workers, SEED, args.out)
        learn(train, val_examples, layers, settings, partial(look_losses, first_sight=args.first_sight))
        return
    if args.look:
        load_stage(layers, args.look, False)
    summary = {error: check(layers, val, args.gso, error, args.first_sight, args.batch, args.workers) for error in ("small", "large")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    for error, subsets in summary.items():
        for subset, numbers in subsets.items():
            print(error, subset, " ".join(f"{k}={v:.3g}" for k, v in numbers.items()), flush=True)


if __name__ == "__main__":
    main()
