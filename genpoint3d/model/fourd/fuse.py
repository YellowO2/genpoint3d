# box: fuse (each object's surfaces behind each pixel, placed by its poses, voted into its own cells)
import argparse
import multiprocessing
from pathlib import Path
import numpy as np
from genpoint3d.model.fourd.build import Clip, Targets, objects, made_keys, prefix, depth_field, skinned, FINE
from genpoint3d.model.fourd.pi4_layers import LAYERS, frame_pixels, rays

STEPS_ALONG = 24
MARGIN = 0.02
CELLS = 64
CENTRES = (np.stack(np.meshgrid(*[np.arange(CELLS)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / CELLS - 0.5


def visible(c, b, f, x, y):
    depth = np.asarray(c.depth[f], np.float64); H, W = depth.shape
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    xi, yi = x.astype(int).clip(0, W - 1), y.astype(int).clip(0, H - 1)
    mine = c.inner[f] == b + 1
    return inside & mine[yi * mine.shape[0] // H, xi * mine.shape[1] // W], depth[yi, xi]


def segments(z, count):
    pairs = [(z[..., 2 * k], z[..., 2 * k + 1], count >= 2 * k + 2) for k in range(LAYERS // 2)]
    return [(near[ok], far[ok], ok) for near, far, ok in pairs]


def fused_clip(job):
    clip_name, bodies, data, layers_dir, out = job
    c = Clip(clip_name, data)
    for b in bodies:
        n = f"{clip_name}_{b}"
        box = Targets("true", objects([c], made_keys("true"), "true")).box(c, b)
        centre, rotation, scale = box
        local_cells = (CENTRES / scale @ rotation.T + centre) * c.scales[b] @ c.turns[b].T
        inside, covered = np.zeros(CELLS ** 3), np.zeros(CELLS ** 3)
        for p in sorted(layers_dir.glob(f"{n}_*.npz")):
            f = int(p.stem.rsplit("_", 1)[1])
            x, y = frame_pixels(c, f)
            seen, _ = visible(c, b, f, x, y)
            layers = np.load(p)
            directions = rays(c, f, x, y)
            to_local = np.linalg.inv(c.in_cam[b, f])
            hit = np.zeros(CELLS ** 3, bool)
            for near, far, ok in segments(layers["z"], layers["count"] * seen):
                d = directions[ok]
                along = (d[None] * (near + np.linspace(0, 1, STEPS_ALONG)[:, None] * (far - near))[..., None]).reshape(-1, 3)
                local = (np.c_[along, np.ones(len(along))] @ to_local.T)[:, :3]
                cell = np.floor(((np.linalg.solve(c.turns[b], local.T).T / c.scales[b] - centre) @ rotation * scale + 0.5) * CELLS).astype(int)
                cell = cell[((cell >= 0) & (cell < CELLS)).all(1)]
                hit[np.ravel_multi_index(cell.T, (CELLS,) * 3)] = True
            K, H, W = c.K[f], *np.asarray(c.depth[f]).shape
            mine = c.inner[f] == b + 1
            cam = (np.c_[local_cells, np.ones(len(local_cells))] @ c.in_cam[b, f].T)[:, :3]
            pu, pv = (K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int), (K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
            on = (cam[:, 2] > 0) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
            projected, seen_past = np.zeros(CELLS ** 3, bool), np.zeros(CELLS ** 3, bool)
            projected[on] = mine[pv[on] * mine.shape[0] // H, pu[on] * mine.shape[1] // W]
            seen_past[on] = np.asarray(c.depth[f], np.float64)[pv[on], pu[on]] > cam[on, 2] * (1 + MARGIN)
            inside += hit; covered += projected | hit | seen_past
        filled = np.where(covered > 0, inside / np.maximum(covered, 1), 1.0).reshape((CELLS,) * 3).astype(np.float32)
        np.savez(out / "decoded" / f"{n}.npz", **skinned(filled, *depth_field(c, b, prefix(c, b, 24), box, FINE), box))
        print(n, "inside cells", int((filled > 0.5).sum()), flush=True)



def fused_shapes(args):
    (args.out / "decoded").mkdir(parents=True, exist_ok=True)
    bodies = {}
    for n in sorted({p.stem.rsplit("_", 1)[0] for p in args.layers.glob("*.npz")}):
        clip_name, b = n.rsplit("_", 1)
        bodies.setdefault(clip_name, []).append(int(b))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(fused_clip, [(name, bs, args.data, args.layers, args.out) for name, bs in bodies.items()]))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--layers", type=Path, required=True); p.add_argument("--out", type=Path, required=True); p.add_argument("--workers", type=int, default=3)
    fused_shapes(p.parse_args())


if __name__ == "__main__":
    main()
