"""Step 3 input: a body's points, feature vector and empty cells, and the frame it shows most in, with its mask there."""

from dataclasses import dataclass

import numpy as np

from genpoint3d.external.fixer.EmptyCells import EmptyCells

FEATURE_SIZE = 256


@dataclass(frozen=True)
class Body:
    points: np.ndarray
    feature: np.ndarray
    empty: EmptyCells
    image: np.ndarray | None = None
    image_mask: np.ndarray | None = None
