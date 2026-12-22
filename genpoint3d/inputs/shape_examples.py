import argparse
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from genpoint3d.data.clips import SPLITS
from genpoint3d.external.fixer.load_example import load_example
from genpoint3d.external.fixer.make.main import make, with_view
from genpoint3d.external.fixer.make.save_examples import save_examples
from genpoint3d.external.fixer.tools.true_mesh import true_mesh

SURFACE_SAMPLES = 400000


def make_clip(name, args):
    start = time.time()
    examples = make(Path(args.kubric) / name, Path(args.twins) / f"{name}.npz", args.depth)
    save_examples(examples, args.out)
    print(f"{name}: {len(examples)} bodies, {time.time() - start:.1f} s", flush=True)
    return [e.name for e in examples]


def view_clip(item, args):
    name, files = item
    segments = np.load(Path(args.twins) / f"{name}.npz")["seg"]
    save_examples([with_view(load_example(f), Path(args.kubric) / name, segments) for f in files], args.out)
    print(f"{name}: {len(files)} bodies given their best frame", flush=True)
    return [f.stem for f in files]


def check(name, args):
    example = load_example(Path(args.out) / f"{name}.npz")
    corners, walls = true_mesh(example.asset, example.size, args.gso)
    surface = trimesh.sample.sample_surface(trimesh.Trimesh(corners, walls, process=False), SURFACE_SAMPLES, seed=0)[0]
    gap = cKDTree(surface).query(example.body.points)[0] / example.size
    return np.median(gap), example.body.empty.at(surface).mean(), example.body.empty.cells.mean(), len(example.body.points)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kubric", required=True)
    p.add_argument("--twins", required=True)
    p.add_argument("--gso", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--views-for", help="folder of made body examples: write them again to --out with their best frame, without making them again")
    p.add_argument("--depth", help="folder of Depth Pro 2 depth a clip, in place of the true depth; only clips with one are made")
    p.add_argument("--check", type=int, default=0, help="bodies to check against their true mesh")
    args = p.parse_args()
    listed = (SPLITS / f"{args.split}.txt").read_text().split()
    names = [n for n in listed if (Path(args.twins) / f"{n}.npz").exists() and (Path(args.kubric) / n / f"{n}.npy").exists() and (not args.depth or (Path(args.depth) / f"{n}.npy").exists())][args.first: args.first + args.clips]
    made = {f.name.split("_")[0] for f in Path(args.out).glob("*.npz")} if Path(args.out).exists() else set()
    print(f"{args.split}: {len(names)} clips with a MOVi-F twin and a points file, from {names[0]} to {names[-1]}, {len(made & set(names))} already made", flush=True)
    names = [n for n in names if n not in made]
    with Pool(args.workers) as pool:
        if args.views_for:
            by_clip = {}
            for f in sorted(Path(args.views_for).glob("*.npz")):
                by_clip.setdefault(f.name.split("_")[0], []).append(f)
            items = [(n, by_clip[n]) for n in names if n in by_clip]
            bodies = sorted(b for made in pool.imap_unordered(partial(view_clip, args=args), items) for b in made)
            print(f"{len(bodies)} bodies given their best frame, from {len(items)} clips", flush=True)
            return
        bodies = sorted(b for made in pool.imap_unordered(partial(make_clip, args=args), names) for b in made)
        print(f"{len(bodies)} bodies from {len(names)} clips", flush=True)
        if args.check:
            picked = [bodies[i] for i in np.linspace(0, len(bodies) - 1, args.check).astype(int)]
            rows = np.array(pool.map(partial(check, args=args), picked))
            print(f"checked {len(picked)} bodies: seen point to true surface, share of size, median of medians {np.median(rows[:, 0]):.4f}, worst {rows[:, 0].max():.4f}; "
                  f"true surface in empty cells mean {rows[:, 1].mean():.4f}, worst {rows[:, 1].max():.4f}; cube empty mean {rows[:, 2].mean():.2f}; "
                  f"points a body median {int(np.median(rows[:, 3]))}, least {int(rows[:, 3].min())}", flush=True)


if __name__ == "__main__":
    main()
