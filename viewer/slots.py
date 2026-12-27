# a made-up scene as a trained model says it, every patch asked, each shape in the colour of the true shape its patch looks at: python viewer/slots.py b000000 ~/outputs/blocks_one/step.pt
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from genpoint3d.model.shape_slots import to_gpu
from genpoint3d.model.patch_shapes import FRAMES, MADE_UP, PATCHES, Answers, Scenes, answers_of, joined, kept_model, still_shapes, true_shapes_found
from save import save_meshes

GRID = 64
COLOURS = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0], [166, 86, 40], [247, 129, 191], [0, 170, 170], [200, 180, 0], [90, 90, 220], [140, 200, 60], [220, 90, 120], [120, 180, 255], [255, 190, 90], [150, 40, 40], [40, 120, 40]])
FLOOR_COLOUR = [214, 178, 120]


def posed(turns, shifts):
    poses = np.tile(np.eye(4), (*turns.shape[:2], 1, 1))
    poses[..., :3, :3], poses[..., :3, 3] = turns, shifts
    return poses


def shape_meshes(shapes):
    pieces = []
    for piece in (shapes.used[0] > 0.5).nonzero()[:, 0].tolist():
        knobs, turn, shift = shapes.knobs[0, piece], shapes.turns[0, piece], shapes.shifts[0, piece]
        wide, deep, high, _, dilate, taper, bend, _ = knobs.tolist()
        half = torch.tensor([wide * max(taper, 1) / 2 + abs(bend) * high / 2, deep * max(taper, 1) / 2, high / 2], device=knobs.device) + dilate + 0.06 * knobs[:3].amax()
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


def solid_scene(said, hits, grey):
    pieces = [shape_meshes(said.shapes.picked([i])) for i in range(len(said.turns))]
    drawn = [i for i, one in enumerate(pieces) if one]
    colours = [np.tile(FLOOR_COLOUR if hits[i] in grey else COLOURS[hits[i] % len(COLOURS)], (len(pieces[i][0].vertices), 1)) for i in drawn]
    return [pieces[i][0] for i in drawn], colours, posed(said.turns[drawn].cpu().numpy(), said.shifts[drawn].cpu().numpy())


@torch.no_grad()
def made_up_scene(name, path):
    notes, camera, truth = Scenes([name])[0]
    truth = to_gpu(truth)
    said = answers_of(kept_model(path), notes, camera, torch.arange(FRAMES * PATCHES ** 2, device="cuda"))
    kept = joined(said)
    print({k: round(v.item(), 3) for k, v in true_shapes_found(said.picked(kept), truth).items()})
    true = Answers(still_shapes(truth["knobs"][:, None]), truth["turns"], truth["shifts"], truth["shifts"], truth["knobs"][:, 0], truth["knobs"])
    looked, saved = truth["hit"][truth["hit"] >= 0].unique(), np.load(MADE_UP / f"{name}.scene.npz")
    ground = [len(truth["knobs"]) - 1]
    cameras = np.linalg.inv(saved["extrinsics"])
    cameras[:, :3, 3] = truth["eyes"].cpu().numpy()
    pictures = cv2.imread(str(MADE_UP / f"{name}.png"))[..., ::-1].reshape(FRAMES, *saved["hw"], 3)
    out = Path.home() / "outputs/show" / name
    save_meshes(out / "true_shapes.npz", *solid_scene(true.picked(looked), looked.tolist(), ground), cameras, saved["intrinsics"][0], pictures)
    save_meshes(out / f"model_{path.parent.name}.npz", *solid_scene(said.picked(kept), truth["hit"][kept].tolist(), ground), cameras, saved["intrinsics"][0], pictures)
    print("saved", out)


if __name__ == "__main__":
    made_up_scene(sys.argv[1], Path(sys.argv[2]))
