"""Step 4: what the video showed of the bodies, the target of the search."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Seen:
    points_in_body: np.ndarray
    owner: np.ndarray
    tracks: np.ndarray
    visible: np.ndarray
