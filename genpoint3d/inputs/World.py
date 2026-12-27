"""Step 1, generate data: the world the engine plays, rigid bodies on a floor."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class World:
    bodies: tuple
    floor_friction: float
    floor_bounce: float
    floor_rolling: float
    floor_spinning: float
    gravity: np.ndarray
    fps: float
    still_pieces: tuple = ()
    hull_points: int = -1
