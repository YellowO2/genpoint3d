"""Step 3 test: one body's scores, the shape layers' and the hull's."""

from dataclasses import dataclass

from genpoint3d.evaluate.shape.MeshScore import MeshScore
from genpoint3d.external.fixer.Shape import Shape


@dataclass(frozen=True)
class Evaluation:
    layers: MeshScore
    hull: MeshScore
    made: Shape
    grid_seconds: float
