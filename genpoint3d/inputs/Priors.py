"""Step 1's output: the camera path, intrinsics and depth of each frame."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Priors:
    world_to_cam: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
