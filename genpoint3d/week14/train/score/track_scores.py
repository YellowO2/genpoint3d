import torch

from genpoint3d.week14.train.score.Prediction import Prediction
from genpoint3d.week14.train.score.ScoreSettings import ScoreSettings
from genpoint3d.week14.train.tools.batch import same_group, to_metres
from genpoint3d.week14.train.tools.likeness import SAME, likeness
from genpoint3d.week14.train.tools.metrics import MOVING_PX, at_query, motion_px, tapvid3d_metrics


def track_scores(prediction: Prediction, judging: ScoreSettings) -> dict:
    b, j = prediction.batch, judging
    out = {}
    vis, q = b["visibility"], b["query_t"]
    gt_m, pred_m = to_metres(b["traj"], b), to_metres(prediction.tracks, b)
    static = at_query(gt_m, q).expand_as(gt_m)
    if j.min_motion_px:
        moving = motion_px(gt_m, vis, b["intrinsics_256"], b["extrinsics"], q) > j.min_motion_px
        out["moving_frac"] = moving.float().mean(1)
        vis = vis & moving[:, None]
        d_gt, d_pr = gt_m - static, pred_m - static
        on_vis = lambda x: (x * vis).flatten(1).sum(1)
        out["disp_ratio"] = on_vis(d_pr.norm(dim=-1)) / on_vis(d_gt.norm(dim=-1))
        out["disp_cos"] = (on_vis(torch.nn.functional.cosine_similarity(d_pr, d_gt, dim=-1))
                           / vis.flatten(1).sum(1))
    if j.oracle_axis:
        pred_m = pred_m.clone()
        a = "xyz".index(j.oracle_axis)
        pred_m[..., a] = gt_m[..., a]
    m = tapvid3d_metrics(pred_m, gt_m, vis, b["intrinsics_256"], b["extrinsics"], space=j.space,
                         scaling=j.scaling, per_clip=True)
    out.update({k: v for k, v in m.items() if k.startswith("pts_within_") or k == "average_pts_within_thresh"})
    out["apd_static"] = _apd(static, gt_m, vis, b, j.scaling, j.space)
    if prediction.visibility is not None:
        out.update(_jaccard_scores(pred_m, gt_m, prediction, j))
    if prediction.groups is not None:
        out.update(_group_scores(prediction.groups, b))
    if prediction.down_scored is not None:
        cos = torch.nn.functional.cosine_similarity(prediction.down.float(), b["down"].float(), dim=-1)
        deg = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
        out["down_deg"] = torch.where(prediction.down_scored, deg, torch.full_like(deg, float("nan")))
    if j.space == "3d" and not j.min_motion_px:
        moving = motion_px(gt_m, vis, b["intrinsics_256"], b["extrinsics"], q) > MOVING_PX
        mv = vis & moving[:, None]
        out["apd_moving"] = _apd(pred_m, gt_m, mv, b, "none")
        out["apd_moving_static"] = _apd(static, gt_m, mv, b, "none")
        out.update(_hidden_scores(pred_m, gt_m, vis, moving, q, b, j))
        if j.cutoff:
            out.update(_split_scores(pred_m, gt_m, vis, mv, b, j))
        else:
            out.update(_query_side_scores(pred_m, gt_m, vis, moving, q, b))
    return out


def _group_scores(groups: torch.Tensor, b: dict) -> dict:
    v = groups.float()
    said = likeness(v[:, :, None], v[:, None]) > SAME
    true = same_group(b)
    off = ~torch.eye(v.shape[1], dtype=torch.bool, device=v.device)
    said, true = said & off, true & off
    both = (said & true).flatten(1).sum(1).float()
    return {"group_right": both / said.flatten(1).sum(1).clamp_min(1),
            "group_found": both / true.flatten(1).sum(1).clamp_min(1)}


def _jaccard_scores(pred_m, gt_m, prediction: Prediction, j: ScoreSettings) -> dict:
    b = prediction.batch
    T = j.cutoff or gt_m.shape[1]
    m = tapvid3d_metrics(pred_m[:, :T], gt_m[:, :T], b["visibility"][:, :T],
                         b["intrinsics_256"][:, :T], b["extrinsics"][:, :T],
                         pred_visible=prediction.visibility[:, :T] > 0,
                         space=j.space, scaling=j.scaling, per_clip=True)
    return {k: m[k] for k in ("average_jaccard", "occlusion_accuracy")}


def _split_scores(pred_m, gt_m, vis, moving, b: dict, j: ScoreSettings) -> dict:
    C, T = j.cutoff, gt_m.shape[1]
    last, before = gt_m[:, C - 1:C], gt_m[:, C - 2:C - 1]
    steps = torch.arange(T, device=gt_m.device, dtype=gt_m.dtype) - (C - 1)
    stop = last.expand_as(gt_m)
    velocity = last + steps[None, :, None, None] * (last - before)
    future = torch.arange(T, device=gt_m.device) >= C
    out = {}
    for name, points, scaling in (("apd", vis, j.scaling), ("apd_moving", moving, "none")):
        for part, frames in (("_obs", ~future), ("_fut", future)):
            out[name + part] = _apd(pred_m, gt_m, points & frames[None, :, None], b, scaling)
        mask = points & future[None, :, None]
        out[name + "_stop_fut"] = _apd(stop, gt_m, mask, b, scaling)
        out[name + "_cv_fut"] = _apd(velocity, gt_m, mask, b, scaling)
    return out


def _hidden_scores(pred_m, gt_m, vis, moving, q, b: dict, j: ScoreSettings) -> dict:
    T = gt_m.shape[1]
    frame = torch.arange(T, device=gt_m.device)[None, :, None]
    observed = frame < j.cutoff if j.cutoff else torch.ones_like(frame, dtype=torch.bool)
    hidden = ~vis & observed
    seen = torch.where(vis, frame, -1).cummax(1).values
    last = torch.where(seen >= 0, seen, q[:, None])
    lastseen = gt_m.gather(1, last[..., None].expand_as(gt_m))
    out = {}
    for name, points, scaling in (("apd", torch.ones_like(moving), j.scaling), ("apd_moving", moving, "none")):
        mask = hidden & points[:, None]
        out[name + "_hidden"] = _apd(pred_m, gt_m, mask, b, scaling)
        out[name + "_hidden_lastseen"] = _apd(lastseen, gt_m, mask, b, scaling)
    return out


def _query_side_scores(pred_m, gt_m, vis, moving, q, b: dict) -> dict:
    T = gt_m.shape[1]
    before = q[:, None, :] - torch.arange(T, device=gt_m.device)[None, :, None]
    mv = moving[:, None].expand_as(vis)
    out = {}
    for kind, m in (("seen", vis & mv), ("hidden", ~vis & mv)):
        out[f"apd_moving_{kind}_after"] = _apd(pred_m, gt_m, m & (before < 0), b, "none")
        out[f"apd_moving_{kind}_before"] = _apd(pred_m, gt_m, m & (before > 0), b, "none")
    for name, lo, hi in (("1_4", 1, 4), ("5_12", 5, 12), ("13", 13, T)):
        out[f"apd_moving_before_{name}"] = _apd(pred_m, gt_m, mv & (before >= lo) & (before <= hi), b, "none")
    return out


def _apd(pred_m, gt_m, mask, b: dict, scaling: str, space: str = "3d"):
    return tapvid3d_metrics(pred_m, gt_m, mask, b["intrinsics_256"], b["extrinsics"], space=space,
                            scaling=scaling, per_clip=True)["average_pts_within_thresh"]
