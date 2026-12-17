import torch

from genpoint3d.week14.train.tools.kabsch import robust_kabsch

MIN_SHARED = 3
REFITS = 3


def rigid_tracks(tracks, weight, query_t, segment):
    weight = weight * tracks.isfinite().all(-1)
    tracks = tracks.nan_to_num(0.0)
    fitted = tracks.clone()
    for body in segment.unique():
        on = segment == body
        for q in query_t[on].unique():
            asked = on & (query_t == q)
            shared = weight[q, on][None] * weight[:, on]
            enough = (shared > 0).sum(-1) >= MIN_SHARED
            R, ms, md, _ = robust_kabsch(shared, tracks[q, on][None], tracks[:, on], REFITS)
            carried = torch.einsum("tij,tnj->tni", R, tracks[q, asked][None] - ms[:, None]) + md[:, None]
            fitted[:, asked] = torch.where(enough[:, None, None], carried, tracks[:, asked])
    return fitted
