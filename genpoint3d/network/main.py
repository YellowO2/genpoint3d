"""Step 2, the network: the old model with each body's motion taught."""

import argparse

import genpoint3d.model as week14
from genpoint3d.harness.clips import SPLITS
from genpoint3d.harness.run import OUTPUTS
from genpoint3d.network.MotionTally import MotionTally
from genpoint3d.network.MotionTruth import MotionTruth
from genpoint3d.network.motion_hook import motion_hook
from genpoint3d.network.motion_score import motion_score
from genpoint3d.network.warm_start import warm_start
from genpoint3d.train.Optimiser import Optimiser

OBJECTS = week14.SCRATCH / "movi_objects"
MOTION_LOSS = 1.0


def _run_name():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--run")
    return p.parse_known_args()[0].run


class Model(week14.Model):
    def __init__(self):
        super().__init__()
        if warm_start(self.net):
            self.optimiser = Optimiser(self.net, self.settings, self.hardware)
        run = _run_name()
        self.tally = MotionTally(OUTPUTS / run / "motion.json" if run else None)
        self.last_val = (SPLITS / "val.txt").read_text().split()[-1]
        self.motion_weight, self.steps, self.near, self.last_losses = MOTION_LOSS, 0, None, None

    def train_step(self, clip, truth):
        with motion_hook(self.motion_weight, 1 / self.settings.accum) as hooked:
            tracking = super().train_step(clip, truth)
        motion = sum(hooked.losses)
        if hooked.losses:
            self.tally.losses.append(motion)
        self.steps += 1
        self.last_losses = (tracking, motion)
        return tracking + self.motion_weight * motion

    def queries(self, clip):
        asked, frames, anchor, near = super().queries(clip)
        self.near = near
        return asked, frames, anchor, near

    def predict(self, clip):
        with motion_hook(0.0, 0.0) as hooked:
            pred = super().predict(clip)
        truth = MotionTruth.load(week14.RAW, OBJECTS, clip.name, self.near)
        if truth is not None:
            self.tally.add(*motion_score(hooked.tracker, truth, len(clip.frames), clip.fps))
        if clip.name == self.last_val:
            print(self.tally.close(self.steps), flush=True)
        return pred
