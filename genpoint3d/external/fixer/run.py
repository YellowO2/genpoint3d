import argparse
import faulthandler
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from genpoint3d.external.fixer.evaluate import evaluate
from genpoint3d.external.fixer.learn.LearnSettings import LearnSettings
from genpoint3d.external.fixer.learn.main import learn
from genpoint3d.external.fixer.learn.StageExamples import StageExamples
from genpoint3d.external.fixer.load_example import load_example
from genpoint3d.external.fixer.load_stage import load_stage
from genpoint3d.external.fixer.ShapeLayers import ShapeLayers
from genpoint3d.external.fixer.tools.cubes import EmptyShape
from genpoint3d.external.fixer.tools.true_mesh import true_mesh

VAL_LOSS_BODIES, SEED = 32, 42
START_LIMIT_S = 5400


def spread(files, count):
    return [files[i] for i in np.linspace(0, len(files) - 1, count).astype(int)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["learn", "evaluate"])
    p.add_argument("--weights", required=True, help="3D-Fixer's weights folder")
    p.add_argument("--gso", required=True)
    p.add_argument("--train", nargs="*", default=[], help="folders of body examples of the train clips")
    p.add_argument("--val", required=True, help="body examples of the val clips")
    p.add_argument("--stage", choices=["coarse", "fine"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--rate", type=float, default=1e-5)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50, help="steps between saved stages; a rerun with the same --out resumes from the last")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--image", action="store_true", help="keep 3D-Fixer's image tokens of the body's best frame, the feature added on top")
    p.add_argument("--gpu", type=int, default=0, help="index among the job's GPUs, to teach both stages at once in one job")
    p.add_argument("--out", help="where taught stages or scores go")
    p.add_argument("--taught", nargs="*", default=[], help="taught stage files to load; none: 3D-Fixer as released")
    p.add_argument("--averaged", action="store_true", help="load the EMA weights")
    p.add_argument("--bodies", type=int, default=20)
    p.add_argument("--names", help="file of body names to evaluate, in place of --bodies spread over val")
    p.add_argument("--sample-steps", type=int, default=25, help="sampling steps of both stages")
    p.add_argument("--depth-ratio", type=float, default=0.0, help="share of estimated depth the stages are told the points come from (3D-Fixer's depth-ratio input); 0: true depth")
    p.add_argument("--meshes", type=Path, help="folder to save each body's made mesh, true mesh and seen points in")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if args.mode == "learn":
        faulthandler.dump_traceback_later(START_LIMIT_S, exit=True)
    torch.cuda.set_device(args.gpu)
    layers = ShapeLayers(args.weights, args.image).cuda()
    layers.sampling["steps"] = args.sample_steps
    layers.depth_ratio = args.depth_ratio
    for file in args.taught:
        logging.info("loaded %s into the %s stage", file, load_stage(layers, file, args.averaged))
    val_files = sorted(Path(args.val).glob("*.npz"))
    if args.mode == "learn":
        layers.checkpointed()
        settings = LearnSettings(args.stage, args.steps, args.batch, args.rate, args.every, args.save_every, args.workers, SEED, args.out)
        train = StageExamples(sorted(f for folder in args.train for f in Path(folder).glob("*.npz")), args.stage, args.gso, True)
        val = StageExamples(spread(val_files, VAL_LOSS_BODIES), args.stage, args.gso, False)
        logging.info("%s stage: %d train bodies, %d val bodies, %d steps of %d", args.stage, len(train), len(val), args.steps, args.batch)
        learn(train, val, layers, settings)
        return
    rows = []
    picked = [Path(args.val) / f"{n}.npz" for n in Path(args.names).read_text().split()] if args.names else spread(val_files, args.bodies)
    for file in picked:
        example = load_example(file)
        start = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            result = evaluate(example, layers, args.gso, SEED)
        except EmptyShape:
            rows.append({"body": example.name, "empty": True})
            logging.info("%s: empty shape", example.name)
            continue
        row = {"body": example.name, "empty": False, "size_m": example.size, "points": len(example.body.points), "frames": example.frames_seen,
               "chamfer_share": result.layers.chamfer_share, "iou": result.layers.iou, "unseen_chamfer_share": result.layers.unseen_chamfer_share,
               "unseen_covered": result.layers.unseen_covered, "hull_chamfer_share": result.hull.chamfer_share, "hull_iou": result.hull.iou,
               "hull_unseen_chamfer_share": result.hull.unseen_chamfer_share, "hull_unseen_covered": result.hull.unseen_covered, "pieces": len(result.made.pieces), "seconds": time.time() - start,
               "grid_seconds": result.grid_seconds, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        rows.append(row)
        logging.info(json.dumps(row))
        if args.meshes:
            args.meshes.mkdir(parents=True, exist_ok=True)
            true_vertices, true_faces = true_mesh(example.asset, example.size, args.gso)
            np.savez(args.meshes / f"{example.name}.npz", vertices=result.made.vertices, faces=result.made.faces, true_vertices=true_vertices,
                     true_faces=true_faces, seen_points=example.body.points, **row)
    done = [r for r in rows if not r["empty"]]
    mean = lambda key: float(np.mean([r[key] for r in done]))
    iou_all = float(np.sum([r["iou"] for r in done]) / len(rows))
    logging.info("bodies %d, empty %d; shape layers: chamfer share mean %.4f median %.4f, IoU mean %.3f (empty as 0: %.3f); hull: chamfer share mean %.4f, IoU mean %.3f; "
                 "pieces mean %.1f; %.1f s a body", len(rows), len(rows) - len(done), mean("chamfer_share"), float(np.median([r["chamfer_share"] for r in done])),
                 mean("iou"), iou_all, mean("hull_chamfer_share"), mean("hull_iou"), mean("pieces"), mean("seconds"))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
