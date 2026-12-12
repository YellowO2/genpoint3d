import torch

from genpoint3d.week14.train.score.Prediction import Prediction
from genpoint3d.week14.train.tools.batch import whole_frames
from genpoint3d.week14.train.tools.visibility import visible_target


def visibility_scores(prediction: Prediction) -> dict:
    logits = prediction.visibility
    vis = prediction.batch["visibility"]
    observed = whole_frames(prediction.visual_mask)[:, :, None]
    target = visible_target(vis, observed)
    right = ((logits > 0) == target).float()
    return {"vis_acc": right.flatten(1).mean(1),
            "vis_acc_hidden": _per_clip(right, ~vis & observed),
            "vis_acc_visible": _per_clip(right, vis & observed)}


def _per_clip(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return (x * valid).flatten(1).sum(1) / valid.flatten(1).sum(1)
