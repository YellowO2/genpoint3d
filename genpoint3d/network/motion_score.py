"""Step 2, motion validation: one clip's bodies scored against its objects."""

import numpy as np
import torch

from genpoint3d.network.Motion import Motion
from genpoint3d.network.MotionTruth import MotionTruth
from genpoint3d.network.motion_errors import motion_errors
from genpoint3d.network.tools.body_objects import body_objects
from genpoint3d.train.tools.kabsch import MIN_POSE_POINTS
from genpoint3d.train.tools.track import Tracker


def motion_score(run: Tracker, truth: MotionTruth, given: int, fps: float) -> tuple[np.ndarray, int, int]:
    world = run.world
    metres_per_unit = float(run.cond["fine_proj"][0, 0, 2, :3].norm())
    said = Motion.of_world(world, metres_per_unit, fps)
    objects = len(truth.moving)
    thing = body_objects(world._members().cpu(), truth.segment, objects)
    labelled = truth.segment[truth.segment >= 0]
    sought = truth.moving & (torch.bincount(labelled, minlength=objects) >= MIN_POSE_POINTS)
    found = sought & torch.isin(torch.arange(objects), thing)
    return motion_errors(said, truth, thing, given), int(sought.sum()), int(found.sum())
