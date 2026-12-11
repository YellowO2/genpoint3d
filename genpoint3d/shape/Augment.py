"""Step 3.1: turn, stretch and shift a cube's contents, as 3D-Fixer does."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

TURN_DEG, STRETCH, SHIFT = 180.0, (0.9, 1.1), 0.05


@dataclass(frozen=True)
class Augment:
    turn: np.ndarray
    stretch: float
    shift: np.ndarray

    @staticmethod
    def none():
        return Augment(np.eye(3), 1.0, np.zeros(3))

    @staticmethod
    def drawn(rng):
        angles = rng.uniform(-1, 1, 3) * np.radians(TURN_DEG)
        return Augment(Rotation.from_euler("zyx", angles).as_matrix(), float(rng.uniform(*STRETCH)), rng.uniform(-1, 1, 3) * SHIFT)

    def apply(self, points):
        return self.stretch * points @ self.turn.T + self.shift

    def undo(self, points):
        return ((points - self.shift) / self.stretch) @ self.turn
