"""Step 2, look: what a body looks like, DINOv3 features of a square crop around its mask, read at its points' pixels."""

import numpy as np
import torch
import torch.nn.functional as F

from genpoint3d.prepare.VisualEncoder import VisualEncoder
from genpoint3d.tools.feature_lookup import sample_at

CROP = 224
ROOM = 1.2
LEAST_SIDE = 32
BATCH = 64


def square_box(mask):
    v, u = np.nonzero(mask)
    side = max(LEAST_SIDE, int(np.ceil(ROOM * max(np.ptp(u), np.ptp(v)) + 1)))
    return int((u.min() + u.max() + 1 - side) // 2), int((v.min() + v.max() + 1 - side) // 2), side


def cropped(frame, box):
    x0, y0, side = box
    H, W = frame.shape[:2]
    out = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    out[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    x = torch.from_numpy(out).permute(2, 0, 1)[None].float()
    return F.interpolate(x, size=(CROP, CROP), mode="bilinear", align_corners=False, antialias=True)[0].permute(1, 2, 0).round().byte()


class Appearance:
    def __init__(self, device):
        self.device = device
        self.encoder = VisualEncoder(image_size=CROP).to(device).eval()

    def grids(self, frames, masks):
        boxes = [square_box(m) for _, m in masks]
        crops = torch.stack([cropped(frames[t], b) for (t, _), b in zip(masks, boxes)])
        out = torch.cat([self.encoder(crops[i:i + BATCH].to(self.device)).half().cpu() for i in range(0, len(crops), BATCH)])
        return out, boxes


def read(grid, box, uv):
    x0, y0, side = box
    inside = (torch.as_tensor(uv, dtype=torch.float32) - torch.tensor([x0, y0]) + 0.5) * (CROP / side) - 0.5
    return sample_at(grid[None].float(), inside[None], (CROP, CROP))[0]
