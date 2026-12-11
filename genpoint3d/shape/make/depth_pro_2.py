"""Step 3 data: a clip's Depth Pro 2 depth in place of the true depth, scaled to the true depth's median."""

from dataclasses import replace

import numpy as np


def depth_pro_2(scene, folder):
    raw = np.load(folder / f"{scene.name}.npy").astype(np.float64)
    if raw.shape != scene.depth.shape:
        raise ValueError(f"{scene.name}: Depth Pro 2 depth {raw.shape}, true depth {scene.depth.shape}")
    far = np.isinf(raw)
    ratio = float(np.median(scene.depth[~far] / raw[~far]))
    print(f"{scene.name}: Depth Pro 2 depth scaled by {ratio:.3f}, the clip's median true / Depth Pro 2; infinitely far {far.mean():.2%}, where the true depth's median is {np.median(scene.depth[far]) if far.any() else float('nan'):.1f} m against {np.median(scene.depth):.1f} m over the clip", flush=True)
    return replace(scene, depth=raw * ratio)
