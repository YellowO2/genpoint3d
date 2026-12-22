"""Step 3.1: points and empty cells as 3D-Fixer's voxel inputs, and the body's frame as its image inputs."""

from dataclasses import dataclass

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from threeDFixer.datasets.utils import process_instance_image_only, process_scene_image, voxelize_pcd

from genpoint3d.external.fixer.tools.cubes import GRID

CORNERS = np.stack(np.meshgrid(*[[-0.25 / GRID, 0.25 / GRID]] * 3, indexing="ij"), -1).reshape(-1, 3)
IMAGE_SIZE = 518


@dataclass(frozen=True)
class StageInput:
    points: torch.Tensor
    mask: torch.Tensor
    feature: torch.Tensor
    instance: torch.Tensor | None
    scene: torch.Tensor | None


def cell_centres():
    axis = (np.arange(GRID) + 0.5) / GRID - 0.5
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)


def image_inputs(body):
    if body.image is None:
        return None, None
    image = Image.fromarray(np.dstack([body.image, np.full(body.image.shape[:2], 255, np.uint8)]), "RGBA")
    instance, alpha = process_instance_image_only(image, body.image_mask, IMAGE_SIZE)
    return torch.cat([instance, alpha]), process_scene_image(image, body.image_mask, IMAGE_SIZE)[1]


def stage_input(body, cube, augment):
    points = augment.apply(cube.normalised(body.points.astype(np.float64)))
    occupied, seen = voxelize_pcd(points, np.ones(len(points), np.float32), clip_range_first=True, return_mask=True)
    centres = cell_centres()
    empty = np.all([body.empty.at(cube.in_body(augment.undo(centres + corner))) for corner in CORNERS], 0).reshape(1, GRID, GRID, GRID)
    empty = rearrange(torch.from_numpy(empty).float(), "c (x n1) (y n2) (z n3) -> (n1 n2 n3 c) x y z", n1=4, n2=4, n3=4)
    return StageInput(occupied.float(), torch.cat([seen, empty]), torch.from_numpy(body.feature).float(), *image_inputs(body))
