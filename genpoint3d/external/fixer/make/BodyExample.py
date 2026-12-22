"""Step 3 data: one Kubric body, its inputs and what its true shape is."""

from dataclasses import dataclass

from genpoint3d.external.fixer.Body import Body


@dataclass(frozen=True)
class BodyExample:
    name: str
    body: Body
    asset: str
    size: float
    frames_seen: int
