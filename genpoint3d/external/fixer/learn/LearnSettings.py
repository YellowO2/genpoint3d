"""Step 3.1 fine-tune: how one stage of the shape layers is taught."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LearnSettings:
    stage: str
    steps: int
    batch: int
    rate: float
    every: int
    save_every: int
    workers: int
    seed: int
    out_folder: str
