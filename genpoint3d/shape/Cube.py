"""Step 3: a cube in a body's frame, mapped to [-0.5, 0.5]."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cube:
    centre: np.ndarray
    side: float

    def normalised(self, points):
        return (points - self.centre) / self.side

    def in_body(self, points):
        return self.centre + points * self.side
