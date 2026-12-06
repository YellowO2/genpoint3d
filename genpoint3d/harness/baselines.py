from pathlib import Path

import numpy as np

from genpoint3d.harness.score import given_frames, score, sightings, to_first_camera

TRACKER = "tapip3d"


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


def tracker_output(data, split, clip, truth):
    if split != "adt":
        return None
    f = np.load(Path(data) / "adt_tapip3d" / "pred" / f"{clip.name}_world.npz")
    tracks = to_first_camera(f["tracks_XYZ"][:, truth.points].astype(np.float64), truth.world_to_cam)
    return tracks, f["visibility"][:, truth.points].astype(bool)


def scored(data, split, clip, truth):
    output = tracker_output(data, split, clip, truth)
    if output is None:
        return None
    tracks, visible = output
    given = given_frames(truth)
    return {f"{TRACKER}_{name}": score(guess(tracks, visible, clip.query_t, given, with_speed), truth)
            for name, with_speed in (("stays_where_last_seen", False), ("keeps_last_seen_speed", True))}
