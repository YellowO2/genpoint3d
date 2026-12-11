import numpy as np

STRIDE = 4


def cell_depth(depth, res):
    H, W = depth.shape[1:3]
    j = np.arange(res // STRIDE)
    rows = ((2 * STRIDE * j + 1) * H) // (2 * res)
    cols = ((2 * STRIDE * j + 1) * W) // (2 * res)
    return depth[:, rows][:, :, cols].astype(np.float32)
