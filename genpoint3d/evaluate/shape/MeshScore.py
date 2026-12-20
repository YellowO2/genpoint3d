"""Step 3 test: how close a shape is to the true one, whole and on its never-seen side."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MeshScore:
    chamfer_share: float
    iou: float
    unseen_chamfer_share: float
    unseen_covered: float
    seen_chamfer_share: float
