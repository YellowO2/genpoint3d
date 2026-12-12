import numpy as np

from genpoint3d.evaluate.score import sightings


def guess(tracks, visible, query_t, given, with_speed):
    seen = visible & given
    seen[query_t, np.arange(len(query_t))] = True
    ref, other = sightings(seen)
    cols = np.arange(tracks.shape[1])
    at = tracks[ref, cols]
    if with_speed:
        has = (other >= 0) & (other < len(tracks))
        o = np.clip(other, 0, len(tracks) - 1)
        speed = np.where(has[..., None], (at - tracks[o, cols]) / np.where(has, ref - o, 1)[..., None], 0)
        at = at + speed * (np.arange(len(tracks))[:, None] - ref)[..., None]
    return at
