"""Step 3 data: an object seen enough, and its pixels well inside."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeenBody:
    index: int
    inside: np.ndarray
    frames: int
