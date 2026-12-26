# a shape-slots model's scene beside the true meshes, both solid, each object one colour on both sides: python viewer/slots.py f000700 ~/outputs/shape_slots/<run>/step3000.pt
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from genpoint3d.inputs.surface import true_mesh
from genpoint3d.model.shape_slots import FLOOR_RADIUS, FLOOR_THICK, GSO, MOVI, ShapeSlots, camera_numbers, match, true_groups
from save import save_meshes

GRID = 64
COLOURS = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0], [166, 86, 40], [247, 129, 191], [0, 170, 170], [200, 180, 0], [90, 90, 220], [140, 200, 60], [220, 90, 120], [120, 180, 255], [255, 190, 90], [150, 40, 40], [40, 120, 40]])
FLOOR_COLOUR = [160, 160, 160]


def posed(turns, shifts):
    poses = np.tile(np.eye(4), (*turns.shape[:2], 1, 1))
    poses[..., :3, :3], poses[..., :3, 3] = turns, shifts
    return poses


def true_bodies(name, truth):
    meshes = np.load(MOVI / f"{name}.meshes.npz")
    floor = trimesh.creation.cylinder(FLOOR_RADIUS, FLOOR_THICK, sections=96)
    floor.apply_translation([0, 0, -FLOOR_THICK / 2])
    whole = [true_mesh(str(asset), float(scale), str(GSO)).copy() for asset, scale in zip(meshes["asset"], meshes["scale"])] + [floor]
    middles = [*np.load(MOVI / f"{name}.surface.npy").mean(1), np.zeros(3)]
    for mesh, turn, middle in zip(whole, [*meshes["turn"], truth["floor_turn"].cpu().numpy()], middles):
        mesh.vertices = mesh.vertices @ turn.T - middle
    return whole


def shape_meshes(shapes):
    pieces = []
    for piece in (shapes.used[0] > 0.5).nonzero()[:, 0].tolist():
        knobs, turn, shift = shapes.knobs[0, piece], shapes.turns[0, piece], shapes.shifts[0, piece]
        wide, deep, high, _, dilate, taper, bend, _ = knobs.tolist()
        half = torch.tensor([wide * max(taper, 1) / 2 + abs(bend) * high / 2, deep * max(taper, 1) / 2, high / 2], device=knobs.device) + dilate + 0.02 + 0.05 * knobs[:3].amax()
        axes = [torch.linspace(-h, h, GRID, device=knobs.device) for h in half.tolist()]
        local = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(1, -1, 3)
        away = shapes.distance(local @ turn.T + shift)[0, :, piece].reshape(GRID, GRID, GRID).cpu().numpy()
        corners, walls, _, _ = marching_cubes(away, 0.0, spacing=tuple((2 * half / (GRID - 1)).tolist()))
        corners = (torch.from_numpy(corners.copy()).to(knobs) - half) @ turn.T + shift
        pieces.append(trimesh.Trimesh(corners.cpu().numpy(), walls))
    return pieces


def main():
    name, path = sys.argv[1], Path(sys.argv[2])
    notes = torch.from_numpy(np.load(MOVI / f"{name}.pi4motion384.npy"))[None].cuda().float().flatten(2, 3)
    truth = true_groups(name)
    model = ShapeSlots().cuda().eval()
    model.load_state_dict(torch.load(path))
    with torch.no_grad():
        said = model(notes, camera_numbers(name)[None].cuda())[0]
        slots, groups = match(said, truth)
        floor = len(truth["points"]) - 1
        colours = [FLOOR_COLOUR if g == floor else COLOURS[i % len(COLOURS)] for i, g in enumerate(groups.tolist())]
        ours, ours_colours = [], []
        for slot, colour in zip(slots.tolist(), colours):
            pieces = shape_meshes(said.shapes.picked([slot]))
            ours.append(trimesh.util.concatenate(pieces))
            ours_colours.append(np.concatenate([np.tile(np.array(colour) * (1 - 0.35 * (k % 2)), (len(p.vertices), 1)) for k, p in enumerate(pieces)]))
        ours_poses = posed(said.turns[slots].cpu().numpy(), said.shifts[slots].cpu().numpy())
        every_true = true_bodies(name, truth)
        true_meshes = [every_true[g] for g in groups.tolist()]
        true_poses = posed(truth["turns"][groups].cpu().numpy(), truth["shifts"][groups].cpu().numpy())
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
