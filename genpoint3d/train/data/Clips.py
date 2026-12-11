from dataclasses import dataclass
from pathlib import Path


@dataclass
class Clips:
    train: list[Path]
    val: list[Path]
    feat_dim: int
    weights: list[float] | None = None
    frames: dict[Path, Path] | None = None
