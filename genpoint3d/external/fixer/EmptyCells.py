"""Step 3 input: the cells camera rays show empty, in a cube of the body."""

from dataclasses import dataclass

import numpy as np

from genpoint3d.external.fixer.Cube import Cube

RESOLUTION = 128


@dataclass(frozen=True)
class EmptyCells:
    cells: np.ndarray
    cube: Cube

    def at(self, points):
        index = np.floor((self.cube.normalised(points) + 0.5) * RESOLUTION).astype(np.int64)
        inside = ((index >= 0) & (index < RESOLUTION)).all(-1)
        found = np.zeros(len(points), bool)
        found[inside] = self.cells[tuple(index[inside].T)]
        return found
