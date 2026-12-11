"""Step 2, motion labels: the true object each body is on, by its points' vote."""

import torch

from genpoint3d.train.tools.kabsch import MIN_POSE_POINTS


def body_objects(members: torch.Tensor, segment: torch.Tensor, objects: int) -> torch.Tensor:
    if len(segment) and int(segment.max()) >= objects:
        raise ValueError(f"a point is on object {int(segment.max())}, but the clip has {objects} with the floor")
    labelled = segment >= 0
    own = members[:, : len(segment)][:, labelled].float()
    votes = torch.zeros(len(members), objects, device=members.device).index_add_(1, segment[labelled], own)
    voters = (own > 0).sum(1)
    return torch.where(voters >= MIN_POSE_POINTS, votes.argmax(1), -1)
