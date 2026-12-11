"""Step 3: a Kubric object's true mesh, sized as Kubric sizes it."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from genpoint3d.tools.kubric_models import FINE, shape


@lru_cache(maxsize=None)
def true_mesh(asset, size, gso_home):
    corners, walls = shape(asset, Path(gso_home), size, FINE)
    return corners, np.array(walls, np.int32)
