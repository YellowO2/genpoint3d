"""Step 3 input: the places one frame's camera rays show empty, in a body's frame."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameEmpty:
    depth: np.ndarray
    intrinsics: np.ndarray
    body_to_cam: np.ndarray
    reach: float

    def at(self, points):
        cam = points.astype(np.float32) @ self.body_to_cam[:3, :3].T.astype(np.float32) + self.body_to_cam[:3, 3].astype(np.float32)
        z = cam[:, 2]
        found = np.zeros(len(points), bool)
        ahead = np.flatnonzero(z > self.reach)
        K = self.intrinsics
        H, W = self.depth.shape
        u = np.floor(cam[ahead, 0] / z[ahead] * K[0, 0] + K[0, 2]).astype(np.int64)
        v = np.floor(cam[ahead, 1] / z[ahead] * K[1, 1] + K[1, 2]).astype(np.int64)
        shown = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not shown.any():
            return found
        which = ahead[shown]
        radius = int(np.ceil(self.reach * K[0, 0] / z[which].min()))
        nearest = cv2.erode(self.depth.astype(np.float32), np.ones((2 * radius + 1,) * 2, np.uint8))
        found[which] = z[which] + self.reach < nearest[v[shown], u[shown]]
        return found
