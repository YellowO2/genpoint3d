from typing import Optional

import torch

from genpoint3d.evaluate.score import THRESHOLDS, median_scale, metres_per_px, transform, within
from genpoint3d.week14.train.tools.camera import to_pixels

HIDDEN_KEYS = ("apd_hidden", "apd_hidden_lastseen", "apd_moving_hidden", "apd_moving_hidden_lastseen")


MOVING_PX = 4.0

def at_query(pts: torch.Tensor, query_t: torch.Tensor) -> torch.Tensor:
    return pts.gather(1, query_t[:, None, :, None].expand(-1, 1, -1, pts.shape[-1]))


def _scale_factor(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor,
                  scaling: str) -> torch.Tensor:
    if scaling == "none":
        return torch.ones(pred.shape[0], 1, 1, 1, device=pred.device)

    if scaling == "median":
        clips = zip(pred.detach().cpu().numpy(), gt.cpu().numpy(), valid.cpu().numpy())
        return torch.tensor([median_scale(p, g, v) for p, g, v in clips], device=pred.device, dtype=pred.dtype)[:, None, None, None]
    pred_n = pred.norm(dim=-1).masked_fill(~valid, float("nan"))
    gt_n = gt.norm(dim=-1).masked_fill(~valid, float("nan"))
    flat = lambda x: x.reshape(x.shape[0], -1)
    if scaling == "mean":
        num, den = flat(gt_n).nanmean(dim=1), flat(pred_n).nanmean(dim=1)
    else:
        raise ValueError(f"unknown scaling {scaling!r}")
    return (num / den.clamp(min=1e-12))[:, None, None, None]


@torch.no_grad()
def motion_px(gt: torch.Tensor, visible: torch.Tensor, intrinsics: torch.Tensor,
              extrinsics: Optional[torch.Tensor] = None,
              query_t: Optional[torch.Tensor] = None) -> torch.Tensor:
    gt_cam = transform(gt, extrinsics) if extrinsics is not None else gt
    mult = metres_per_px(gt_cam[..., 2], intrinsics)
    start = gt[:, :1] if query_t is None else at_query(gt, query_t)
    disp = (gt - start).norm(dim=-1) / mult
    return disp.masked_fill(~visible, 0).amax(dim=1)


@torch.no_grad()
def tapvid3d_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    visible: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: Optional[torch.Tensor] = None,
    pred_visible: Optional[torch.Tensor] = None,
    scaling: str = "median",
    space: str = "3d",
    per_clip: bool = False,
) -> dict:
    B = pred.shape[0]
    if space not in ("2d", "3d"):
        raise ValueError(f"unknown space {space!r}")
    pred = pred * _scale_factor(pred, gt, visible, scaling)

    gt_cam = transform(gt, extrinsics) if extrinsics is not None else gt
    multiplier = metres_per_px(gt_cam[..., 2], intrinsics)

    if space == "2d":
        pred_cam = transform(pred, extrinsics) if extrinsics is not None else pred
        dist_sq = (to_pixels(pred_cam, intrinsics)
                   - to_pixels(gt_cam, intrinsics)).pow(2).sum(-1)
        multiplier = torch.ones_like(multiplier)
    else:
        dist_sq = (pred - gt).pow(2).sum(-1)
    n_visible = visible.flatten(1).sum(1).clamp(min=1)

    out, fracs, jaccards = {}, [], []
    for thresh, inside in zip(THRESHOLDS, within(dist_sq, multiplier)):
        correct = inside & visible

        frac = correct.flatten(1).sum(1) / n_visible
        out[f"pts_within_{thresh}"] = frac
        fracs.append(frac)

        if pred_visible is not None:
            tp = (correct & pred_visible).flatten(1).sum(1)
            fp = (((~visible) | (~inside)) & pred_visible).flatten(1).sum(1)
            jac = tp / (n_visible + fp).clamp(min=1)
            out[f"jaccard_{thresh}"] = jac
            jaccards.append(jac)

    out["average_pts_within_thresh"] = torch.stack(fracs).mean(0)
    if jaccards:
        out["average_jaccard"] = torch.stack(jaccards).mean(0)
        out["occlusion_accuracy"] = (
            (pred_visible == visible).flatten(1).sum(1) / (pred.shape[1] * pred.shape[2])
        )

    assert all(v.shape == (B,) for v in out.values())
    if per_clip:
        empty = ~visible.flatten(1).any(1)
        return {k: v if k == "occlusion_accuracy" else v.masked_fill(empty, float("nan"))
                for k, v in out.items()}
    return {k: v.mean().item() for k, v in out.items()}
