from genpoint3d.week14.train.Interval import Interval
from genpoint3d.week14.train.Report import Report


def merge_scores(interval: Interval, scores: dict, fit_scores: dict | None) -> Report:
    merged = dict(scores)
    if fit_scores is not None:
        merged.update({f"train_{k}": v for k, v in fit_scores.items()})
    if interval.vis_loss is not None:
        merged["train_vis_loss"] = interval.vis_loss
    return Report(step=interval.step, train_loss=interval.train_loss, scores=merged)
