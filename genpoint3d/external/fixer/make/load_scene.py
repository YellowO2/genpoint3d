"""Step 3 data: read one old Kubric clip and its MOVi-F twin's objects."""

from pathlib import Path

import numpy as np

from genpoint3d.data.clips import kubric
from genpoint3d.data.KubricSequenceDataset import KubricSequenceDataset
from genpoint3d.external.fixer.make.KubricScene import KubricScene
from genpoint3d.data.kubric_models import turns


def load_scene(clip_folder, twin_file):
    clip_folder = Path(clip_folder)
    twin = np.load(twin_file)
    _, truth = kubric(clip_folder)
    depth = KubricSequenceDataset.load_depths(str(clip_folder.parent), clip_folder.name)
    scale = depth.shape[1] // twin["seg"].shape[1]
    if depth.shape[1:] != tuple(np.array(twin["seg"].shape[1:]) * scale):
        raise ValueError(f"{clip_folder.name}: depth {depth.shape} and twin segments {twin['seg'].shape} do not match")
    return KubricScene(clip_folder.name, depth, truth.intrinsics, truth.world_to_cam, twin["seg"], turns(twin["quaternions"].astype(np.float64)),
                       twin["positions"].astype(np.float64), [str(a) for a in twin["asset"]], twin["scale"].astype(np.float64))
