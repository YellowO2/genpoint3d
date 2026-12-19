# decoder box, coarse: each filled cell of a cube drawn as a box, after none or the first steps of TRELLIS.2's shape decoder (each splits a cell into its filled eighths); each box's colour read from its 64³ cell's 32 colour numbers by a small network
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist

import trellis2.models as models
from genpoint3d.inputs.trellis_cubes import CKPTS, COLOURED, CUBES, GRID, sparse
from genpoint3d.model.fourd.data import KUBRIC_VAL

CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
BOX_FACES = np.array([f for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)) for f in ((a, b, c), (a, c, d))])
BLOCKS = CUBES.parent / "gso_blocks"
PAINT = CUBES.parent / "paint.pt"
CELLS_PER_CUBE = 500
STEPS = 3000


def painter():
    return torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3))


def centres_of(c, coords=None, grid=GRID):
    coords = c["coords"] if coords is None else coords
    return ((coords.astype(np.float64) + 0.5) / grid - 0.5) / float(c["scale"]) @ c["rotation"].T + c["center"]


def refined(decoder, c, steps):
    with torch.no_grad():
        fine = decoder.upsample(sparse(torch.from_numpy(c["shape"]), c["coords"]), steps)[:, 1:].cpu().numpy()
    coarse = c["coords"].astype(np.int64)
    key = lambda xyz: (xyz[:, 0] * GRID + xyz[:, 1]) * GRID + xyz[:, 2]
    order = np.argsort(key(coarse))
    parent = order[np.searchsorted(key(coarse)[order], key(fine.astype(np.int64) >> steps))]
    return fine, parent


def trained_painter():
    held_out = {str(a) for f in KUBRIC_VAL.glob("*.meshes.npz") for a in np.load(f)["asset"]}
    rng = np.random.default_rng(0)
    numbers, colours = [], []
    for path in sorted(CUBES.glob("*.npz")):
        if path.stem in held_out:
            continue
        c = np.load(path)
        centres = centres_of(c)
        true = np.load(COLOURED / f"{path.stem}.npz")
        pick = rng.choice(len(centres), min(CELLS_PER_CUBE, len(centres)), replace=False)
        numbers.append(c["colour"][pick].astype(np.float32))
        colours.append(true["colours"][cKDTree(true["vertices"]).query(centres[pick])[1]][:, :3] / 255.0)
    x, y = torch.tensor(np.concatenate(numbers)).cuda(), torch.tensor(np.concatenate(colours), dtype=torch.float32).cuda()
    net = painter().cuda()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(STEPS):
        i = torch.randint(len(x), (4096,), device="cuda")
        loss = (net(x[i]) - y[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"painter: {len(numbers)} cubes, {len(x)} cells, train error {loss.item():.4f}", flush=True)
    torch.save(net.state_dict(), PAINT)


def blocks(cube_path, paint, decoder, steps):
    c = np.load(cube_path)
    coords, parent = refined(decoder, c, steps) if steps else (c["coords"], np.arange(len(c["coords"])))
    grid = GRID * 2 ** steps
    centres = centres_of(c, coords, grid)
    rotation = c["rotation"]
    vertices = (centres[:, None] + CORNERS / (grid * float(c["scale"])) @ rotation.T).reshape(-1, 3)
    faces = (BOX_FACES[None] + 8 * np.arange(len(centres))[:, None, None]).reshape(-1, 3)
    normals = np.tile(CORNERS / np.linalg.norm(CORNERS, axis=1, keepdims=True), (len(centres), 1)) @ rotation.T
    with torch.no_grad():
        colours = (paint(torch.tensor(c["colour"][parent], dtype=torch.float32).cuda()).clamp(0, 1) * 255).round().byte().cpu().numpy()
    return dict(vertices=vertices, faces=faces.astype(np.int32), normals=normals, colours=np.repeat(colours, 8, 0), diameter=pdist(centres[ConvexHull(centres).vertices]).max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cubes", type=Path, default=CUBES)
    p.add_argument("--out", type=Path, default=BLOCKS)
    p.add_argument("--like", type=Path, help="a shapes folder (one folder per clip of links to decoded meshes, as build.py's): the same folders, each decoded mesh swapped for its cube's blocks, the cube read from --cubes by the link's file name; a link to a true mesh (a body with no cube) is kept")
    p.add_argument("--steps", type=int, default=0, help="how many of the shape decoder's splitting steps to run first: 0 draws the 64³ cells, 1 the 128³, 2 the 256³")
    args = p.parse_args()
    if not PAINT.exists():
        trained_painter()
    paint = painter().cuda()
    paint.load_state_dict(torch.load(PAINT))
    decoder = None
    if args.steps:
        decoder = models.from_pretrained(CKPTS + "shape_dec_next_dc_f16c32_fp16").eval().cuda()
    if args.like is None:
        args.out.mkdir(parents=True, exist_ok=True)
        for path in sorted(args.cubes.glob("*.npz")):
            np.savez(args.out / path.name, **blocks(path, paint, decoder, args.steps))
    else:
        for clip in sorted(args.like.iterdir()):
            (args.out / clip.name).mkdir(parents=True, exist_ok=True)
            for link in clip.iterdir():
                made = Path(os.readlink(link))
                if made.parent == COLOURED:
                    (args.out / clip.name / link.name).unlink(missing_ok=True)
                    (args.out / clip.name / link.name).symlink_to(made)
                else:
                    np.savez(args.out / clip.name / link.name, **blocks(args.cubes / (made.name if args.cubes != CUBES else link.name), paint, decoder, args.steps))
    print(sum(1 for _ in args.out.rglob("*.npz")), "block shapes in", args.out)


if __name__ == "__main__":
    main()
