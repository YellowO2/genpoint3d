"""Step 3 output: a body's mesh, and the convex pieces it is cut into."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shape:
    vertices: np.ndarray
    faces: np.ndarray
    pieces: list
