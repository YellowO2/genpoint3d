"""Step 4: the bodies the video shows moving, the ones the search varies."""

import numpy as np

from genpoint3d.engine.Search import Search
from genpoint3d.engine.Seen import Seen


def moving_bodies(seen: Seen, search: Search):
    moved = np.zeros(seen.owner.max() + 1, bool)
    for n in range(len(seen.owner)):
        track = seen.tracks[seen.visible[:, n], n]
        if len(track) > 1 and np.linalg.norm(track - track[0], axis=-1).max() > search.still_metres:
            moved[seen.owner[n]] = True
    return np.nonzero(moved)[0]
