"""Step 4: how far a played world's points are from the seen ones."""

import numpy as np

from genpoint3d.engine.Seen import Seen


def gap(poses, seen: Seen):
    pose = poses[:, seen.owner]
    rotation, origin = pose[..., :3, :3], pose[..., :3, 3]
    played = (rotation @ seen.points_in_body[None, :, :, None])[..., 0] + origin
    return float(np.linalg.norm(played - seen.tracks, axis=-1)[seen.visible].mean())
