"""Step 3 data: a Kubric clip's depth, cameras, masks and poses."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KubricScene:
    name: str
    depth: np.ndarray
    intrinsics: np.ndarray
    world_to_cam: np.ndarray
    segments: np.ndarray
    turns: np.ndarray
    places: np.ndarray
    assets: list
    sizes: np.ndarray
