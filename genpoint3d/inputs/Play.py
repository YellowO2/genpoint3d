"""Step 1, generate data: a played world, the full state of every body at every frame."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Play:
    poses: np.ndarray
    centre_speeds: np.ndarray
    spins: np.ndarray
    accelerations: np.ndarray
    spin_accelerations: np.ndarray
    touching: np.ndarray
