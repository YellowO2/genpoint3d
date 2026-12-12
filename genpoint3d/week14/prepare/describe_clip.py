"""Write down a clip's tracks and cameras, in metres."""

import torch

from genpoint3d.week14.CachedClip import CachedClip
from genpoint3d.week14.prepare.ModelInputs import ModelInputs


def describe_clip(x: ModelInputs) -> CachedClip:
    return CachedClip(
        seq_id=x.seq_id,
        traj=x.traj.clone(),
        anchor=x.traj[x.query_t, torch.arange(len(x.query_t))].clone(),
        visibility=x.visibility.clone(),
        query_uv=x.query_uv.clone(),
        query_t=x.query_t.clone(),
        segment=None if x.segment is None else x.segment.clone(),
        centre=None if x.centre is None else x.centre.clone(),
        up=x.up.clone(),
        fps=x.fps,
        hw=tuple(x.frames.shape[1:3]),
        intrinsics=x.intrinsics.clone(),
        extrinsics=x.extrinsics.clone(),
    )
