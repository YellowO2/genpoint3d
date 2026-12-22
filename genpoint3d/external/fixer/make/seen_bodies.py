"""Step 3 data: the objects of a clip seen in enough frames."""

import numpy as np
from scipy.ndimage import binary_erosion

from genpoint3d.external.fixer.make.SeenBody import SeenBody

MIN_PIXELS = 20
MIN_FRAMES = 2


def seen_bodies(scene):
    scale = scene.depth.shape[1] // scene.segments.shape[1]
    seen = []
    for index in range(len(scene.assets)):
        shown = scene.segments == index + 1
        inside = np.stack([binary_erosion(frame, np.ones((3, 3), bool)) for frame in shown]).repeat(scale, 1).repeat(scale, 2)
        frames = int((inside.sum((1, 2)) >= MIN_PIXELS).sum())
        if frames >= MIN_FRAMES:
            seen.append(SeenBody(index, inside, frames))
    return seen
