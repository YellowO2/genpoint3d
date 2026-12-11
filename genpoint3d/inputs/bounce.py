"""Step 1, generate data: a bounce as MuJoCo's contact stiffness and damping."""

import numpy as np

STIFFNESS = 1e5
DAMPING_RATIO = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BOUNCE_MEASURED = (0.940, 0.854, 0.733, 0.633, 0.548, 0.418, 0.322, 0.250, 0.195, 0.147, 0.103, 0.077, 0.061)


def solref(bounce):
    ratio = np.interp(bounce, BOUNCE_MEASURED[::-1], DAMPING_RATIO[::-1])
    return np.stack(np.broadcast_arrays(-STIFFNESS, -2 * ratio * np.sqrt(STIFFNESS)), -1)
