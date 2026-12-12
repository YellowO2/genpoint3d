"""Reframe one raw Kubric clip.

World coordinates go into the fixed frame-0 camera (relative poses only, as
real video gives), in metres. `KubricSample` stores time first, (T, N, ...).
"""

import torch

from genpoint3d.data.KubricSample import KubricSample
from genpoint3d.week14.prepare.ModelInputs import ModelInputs


def _relative_extrinsics(extrinsics: torch.Tensor) -> torch.Tensor:
    """(T, 4, 4) world->cam_t -> cam_0->cam_t: `E[t] @ inv(E[0])`."""
    return extrinsics @ torch.linalg.inv(extrinsics[0])[None]


def _up_in_frame0(extrinsics_world: torch.Tensor) -> torch.Tensor:
    """(3,) Kubric's up, world +z, in the frame-0 camera frame: (T, 4, 4)
    world->cam_t extrinsics, OpenCV axes."""
    return extrinsics_world[0, :3, :3] @ torch.tensor([0.0, 0.0, 1.0])


def _to_frame0(points_world: torch.Tensor, extrinsics: torch.Tensor) -> torch.Tensor:
    """(..., 3) world points -> (..., 3) in the frame-0 camera frame."""
    e0 = extrinsics[0]
    return points_world @ e0[:3, :3].T + e0[:3, 3]


def transform(sample: KubricSample) -> ModelInputs:
    extrinsics_world = torch.from_numpy(sample.extrinsics).float()
    N = sample.traj_3d.shape[1]
    query_t = (torch.zeros(N, dtype=torch.long) if sample.query_t is None
               else torch.from_numpy(sample.query_t).long())
    return ModelInputs(
        seq_id=sample.seq_id,
        frames=torch.from_numpy(sample.frames),
        depths=torch.from_numpy(sample.depths).float(),
        intrinsics=torch.from_numpy(sample.intrinsics).float(),
        extrinsics=_relative_extrinsics(extrinsics_world),
        traj=_to_frame0(torch.from_numpy(sample.traj_3d).float(), extrinsics_world),
        visibility=torch.from_numpy(sample.visibility).bool(),
        query_uv=torch.from_numpy(sample.coords_2d).float()[query_t, torch.arange(N)],
        query_t=query_t,
        up=_up_in_frame0(extrinsics_world),
        fps=sample.fps,
        segment=None if sample.segment is None else torch.from_numpy(sample.segment).long(),
        centre=None if sample.centre_3d is None else _to_frame0(torch.from_numpy(sample.centre_3d).float(),
                                                                extrinsics_world),
    )
