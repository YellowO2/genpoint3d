"""Step 3.1 output: the 64^3 cells the shape covers, in a cube."""

from dataclasses import dataclass

import numpy as np

from genpoint3d.external.fixer.Cube import Cube


@dataclass(frozen=True)
class Grid:
    occupancy: np.ndarray
    cube: Cube
