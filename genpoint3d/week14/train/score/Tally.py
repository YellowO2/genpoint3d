import logging
import time

import torch

from genpoint3d.week14.train.score.Prediction import Prediction
from genpoint3d.week14.train.score.ScoreSettings import ScoreSettings
from genpoint3d.evaluate.score import mean, spread

log = logging.getLogger(__name__)

HEADLINE = ("average_pts_within_thresh", "apd_moving_hidden", "apd_moving_fut")


class Tally:
    def __init__(self, split: str) -> None:
        self.split = split
        self.t0 = time.time()
        self.loss_sum = self.loss_n = 0.0
        self.vals = {}

    def count(self, prediction: Prediction) -> None:
        n = prediction.tracks.shape[0]
        self.loss_sum += prediction.loss * n
        self.loss_n += n

    def merge(self, others: list["Tally"]) -> None:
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
               **{k: mean(torch.cat(v)) for k, v in self.vals.items()},
               **{f"{k}_pm": spread(torch.cat(self.vals[k])) for k in HEADLINE if k in self.vals}}
        moving_key = "average_pts_within_thresh" if judging.min_motion_px else "apd_moving"
        if moving_key in self.vals:
            out["moving_clips"] = int((~torch.cat(self.vals[moving_key]).isnan()).sum())
        log.info(f"    {self.split:<5}" + _line(out) + f"  ({time.time() - self.t0:.0f}s)")
        return out


def _line(m: dict) -> str:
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
    return line + _visible(m)


def _visible(m: dict) -> str:
    if "vis_acc" not in m:
        return ""
    return (f"  vis {m['vis_acc']:.2f} (hid {m['vis_acc_hidden']:.2f}"
            f" seen {m['vis_acc_visible']:.2f})"
            f"  AJ {m['average_jaccard']:.3f} OA {m['occlusion_accuracy']:.3f}")
