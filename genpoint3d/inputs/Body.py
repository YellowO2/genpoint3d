"""Step 1, generate data: one rigid body of the world, its shape, matter and motion."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Body:
    pieces: tuple
    mass: float
    inertia_about_centre: np.ndarray
    centre_of_mass: np.ndarray
    friction: float
    bounce: float
    rolling: float
    spinning: float
    pose: np.ndarray
    centre_speed: np.ndarray
    spin: np.ndarray
    acceleration: np.ndarray
    spin_acceleration: np.ndarray
