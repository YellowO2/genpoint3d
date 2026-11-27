"""Gather per-clip scores across batches, and average them once at the end."""

import logging
import time

import torch

from genpoint3d.train.score.Prediction import Prediction
from genpoint3d.train.score.ScoreSettings import ScoreSettings
from genpoint3d.train.tools.metrics import clip_mean, clip_spread

log = logging.getLogger(__name__)

# The scores a run is kept or dropped on (AGENTS.md): every point, the moving
# points while hidden, the moving points forecast, and the never-seen side of
# each body. Each also gets its clip spread, as KEY_pm.
HEADLINE = ("average_pts_within_thresh", "apd_moving_hidden", "apd_moving_fut", "shape_back")


class Tally:
    """Every score is a mean over CLIPS, and a clip with no point to score (no
    moving point, when the score is restricted to those) is left out of it, as
    scripts/ref_tapip3d.py does. `moving_clips` is how many were left in.

    Per-clip values, averaged once at the end: a mean of batch means would give
    each clip of a short last batch several times its share.

    `split` names the clips in the logged line ("val", "train").
    """

    def __init__(self, split: str) -> None:
        self.split = split
        self.t0 = time.time()
        self.loss_sum = self.loss_n = 0.0
        self.vals = {}

    def count(self, prediction: Prediction) -> None:
        """The batch's loss is a mean over it, so it counts once per clip in it."""
        n = prediction.tracks.shape[0]
        self.loss_sum += prediction.loss * n
        self.loss_n += n

    def merge(self, others: list["Tally"]) -> None:
        """Take in the clips other processes scored."""
        for o in others:
            self.loss_sum += o.loss_sum
            self.loss_n += o.loss_n
            for k, v in o.vals.items():
                self.vals.setdefault(k, []).extend(v)

    def add(self, values: dict) -> None:
        for k, v in values.items():
            self.vals.setdefault(k, []).append(v.float().cpu())

    def mean(self, judging: ScoreSettings) -> dict:
        out = {"val_loss": self.loss_sum / max(self.loss_n, 1),
               **{k: clip_mean(v) for k, v in self.vals.items()},
               **{f"{k}_pm": clip_spread(self.vals[k]) for k in HEADLINE if k in self.vals}}
        moving_key = "average_pts_within_thresh" if judging.min_motion_px else "apd_moving"
        if moving_key in self.vals:
            out["moving_clips"] = int((~torch.cat(self.vals[moving_key]).isnan()).sum())
        log.info(f"    {self.split:<5}" + _line(out) + f"  ({time.time() - self.t0:.0f}s)")
        return out


def _line(m: dict) -> str:
    """The scores worth a glance, each group only if it was scored: loss and
    APD beside the static baseline, moving points, hidden points beside last
    seen, observed and forecast frames beside the stop and constant-speed
    baselines, and the visibility head."""
    line = (f"  loss {m['val_loss']:.4f}"
            f"  APD {m['average_pts_within_thresh']:.3f} (static {m['apd_static']:.3f})")
    if "apd_moving" in m:
        line += (f"  MOVING {m['apd_moving']:.3f} (static {m['apd_moving_static']:.3f})"
                 f"  hid {m['apd_hidden']:.3f} (last {m['apd_hidden_lastseen']:.3f})"
                 f" mv {m['apd_moving_hidden']:.3f} (last {m['apd_moving_hidden_lastseen']:.3f})")
    if "apd_fut" in m:
        line += (f"  OBS {m['apd_obs']:.3f} mv {m['apd_moving_obs']:.3f}"
                 f"  FUT {m['apd_fut']:.3f} (stop {m['apd_stop_fut']:.3f} cv {m['apd_cv_fut']:.3f})"
                 f" mv {m['apd_moving_fut']:.3f} (stop {m['apd_moving_stop_fut']:.3f}"
                 f" cv {m['apd_moving_cv_fut']:.3f})")
    if "group_right" in m:
        line += f"  groups right {m['group_right']:.2f} found {m['group_found']:.2f}"
    if "down_deg" in m:
        line += f"  down off {m['down_deg']:.1f} deg"
    if "shape_back" in m:
        line += (f"  SHAPE back {m['shape_back']:.3f} (seen only {m['shape_back_seen']:.3f}; early {m['shape_back_early']:.3f}"
                 f" late {m['shape_back_late']:.3f}) front {m['shape_front']:.3f} made up {m['shape_made_up']:.3f}"
                 f" imagined {m['imagined']:.0f}  KNOWN mass x{m['known_mass']:.2f} size x{m['known_size']:.2f}"
                 f" colour {m['known_colour']:.3f}  BARS right {m['bars_right']:.2f}, {m['bars']:.1f} a point")
    return line + _visible(m)


def _visible(m: dict) -> str:
    """The visibility head's accuracy: over every entry, then where the
    point is hidden, then where it is in view; then the benchmark's average
    Jaccard and occlusion accuracy, on the observed frames."""
    if "vis_acc" not in m:
        return ""
    return (f"  vis {m['vis_acc']:.2f} (hid {m['vis_acc_hidden']:.2f}"
            f" seen {m['vis_acc_visible']:.2f})"
            f"  AJ {m['average_jaccard']:.3f} OA {m['occlusion_accuracy']:.3f}")
