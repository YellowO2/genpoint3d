# a patch-shapes scene beside the true meshes, both solid, each joined shape its own colour: python viewer/slots.py f000700 ~/outputs/patch_shapes/<run>/answers.pt
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from genpoint3d.model.shape_slots import MOVI, to_gpu, true_solids
from genpoint3d.model.patch_shapes import Scenes, above, joined, kept_answers, superfrustum
from save import save_meshes

GRID = 64
COLOURS = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0], [166, 86, 40], [247, 129, 191], [0, 170, 170], [200, 180, 0], [90, 90, 220], [140, 200, 60], [220, 90, 120], [120, 180, 255], [255, 190, 90], [150, 40, 40], [40, 120, 40]])
FLOOR_COLOUR = [160, 160, 160]


def posed(turns, shifts):
    poses = np.tile(np.eye(4), (*turns.shape[:2], 1, 1))
    poses[..., :3, :3], poses[..., :3, 3] = turns, shifts
    return poses


def shape_meshes(shapes):
    pieces = []
    for piece in (shapes.used[0] > 0.5).nonzero()[:, 0].tolist():
        knobs, turn, shift = shapes.knobs[0, piece], shapes.turns[0, piece], shapes.shifts[0, piece]
        wide, deep, high, _, dilate, taper, bend, _ = knobs.tolist()
        half = torch.tensor([wide * max(taper, 1) / 2 + abs(bend) * high / 2, deep * max(taper, 1) / 2, high / 2], device=knobs.device) + dilate + 0.02 + 0.05 * knobs[:3].amax()
        axes = [torch.linspace(-h, h, GRID, device=knobs.device) for h in half.tolist()]
        local = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(1, -1, 3)
        away = shapes.distance(local @ turn.T + shift)[0, :, piece].reshape(GRID, GRID, GRID).cpu().numpy()
        if away.min() >= 0:
            print(f"piece {piece} not drawn: a hollow shell with no thickness")
            continue
        corners, walls, _, _ = marching_cubes(away, 0.0, spacing=tuple((2 * half / (GRID - 1)).tolist()))
        corners = (torch.from_numpy(corners.copy()).to(knobs) - half) @ turn.T + shift
        pieces.append(trimesh.Trimesh(corners.cpu().numpy(), walls))
    return pieces


def main():
    name, path = sys.argv[1], Path(sys.argv[2])
    truth = to_gpu(Scenes([name])[0][2])
    said = kept_answers(path)
    said = said.picked(joined(said))
    with torch.no_grad():
        at = said.in_box(2048)
        solid = superfrustum(at, said.shapes.knobs) < 0
        higher = above(truth, at @ said.turns[:, 0].transpose(-1, -2) + said.shifts[:, 0, None])
        ground = ((higher * solid).sum(-1) / solid.sum(-1).clamp_min(1) < 0).tolist()
        pieces = [shape_meshes(said.shapes.picked([i])) for i in range(len(ground))]
        drawn = [i for i, one in enumerate(pieces) if one]
        ours = [pieces[i][0] for i in drawn]
        ours_colours = [np.tile(FLOOR_COLOUR if ground[i] else COLOURS[k % len(COLOURS)], (len(m.vertices), 1)) for k, (i, m) in enumerate(zip(drawn, ours))]
        ours_poses = posed(said.turns[drawn].cpu().numpy(), said.shifts[drawn].cpu().numpy())
        true_meshes, true_poses = true_solids(name)[0], posed(truth["turns"].cpu().numpy(), truth["shifts"].cpu().numpy())
        colours = [*COLOURS[:len(true_meshes) - 1], FLOOR_COLOUR]
    print(len(ours), "shapes, inside out:", sum(m.volume < 0 for m in ours))
    cameras = np.linalg.inv(np.load(MOVI / f"{name}.camera.npz")["extrinsics"])
    pictures = np.load(MOVI / f"{name}.npy")
    K = np.load(MOVI / f"{name}.camera.npz")["intrinsics"][0] * pictures.shape[1] / 512
    K[2, 2] = 1
    out = Path.home() / "outputs/show" / name
    save_meshes(out / "true_meshes.npz", true_meshes, [np.tile(c, (len(m.vertices), 1)) for c, m in zip(colours, true_meshes)], true_poses, cameras, K, pictures)
    save_meshes(out / f"model_{path.parent.name}.npz", ours, ours_colours, ours_poses, cameras, K, pictures)
    print("saved", out)


if __name__ == "__main__":
    main()
