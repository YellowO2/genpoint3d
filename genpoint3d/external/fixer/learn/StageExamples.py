"""Step 3.1 fine-tune: bodies as one stage's inputs and true cells."""

import numpy as np
from threeDFixer.datasets.utils import voxelize_mesh
from torch.utils.data import Dataset

from genpoint3d.external.fixer.Augment import Augment
from genpoint3d.external.fixer.load_example import load_example
from genpoint3d.external.fixer.tools.cubes import coarse_cube, fine_cube
from genpoint3d.external.fixer.tools.stage_input import stage_input
from genpoint3d.external.fixer.tools.true_mesh import true_mesh

EDGE = 0.5 - 1e-6


class StageExamples(Dataset):
    def __init__(self, files, stage, gso_home, augmented):
        self.files, self.stage, self.gso_home, self.augmented = list(files), stage, str(gso_home), augmented

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        example = load_example(self.files[i])
        corners, walls = true_mesh(example.asset, example.size, self.gso_home)
        coarse = coarse_cube(example.body.points)
        in_coarse = coarse.in_body(np.clip(coarse.normalised(corners), -EDGE, EDGE))
        cube = coarse
        if self.stage == "fine":
            cube = fine_cube(coarse, voxelize_mesh(coarse.normalised(in_coarse), walls, clip_range_first=False, return_mask=False)[0].numpy())
        augment = Augment.drawn(np.random.default_rng()) if self.augmented else Augment.none()
        inputs = stage_input(example.body, cube, augment)
        target = voxelize_mesh(augment.apply(cube.normalised(in_coarse)), walls, clip_range_first=True, return_mask=False)
        view = {} if inputs.instance is None else {"instance": inputs.instance, "scene": inputs.scene}
        return {"target": target.float(), "points": inputs.points, "mask": inputs.mask, "feature": inputs.feature, **view}
