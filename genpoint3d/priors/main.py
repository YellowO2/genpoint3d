"""Step 1, generate data and priors: the camera and depth of each frame."""

import numpy as np

from genpoint3d.priors.Priors import Priors
from genpoint3d.priors.Vipe import Vipe


def priors(frames: np.ndarray, fps: float, vipe: Vipe) -> Priors:
    return vipe(frames, fps)
