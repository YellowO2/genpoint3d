"""Step 4: how widely and how long the search in rounds looks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Search:
    plays: int = 200
    per_round: int = 16
    kept: int = 4
    widest: float = 3.0
    still_metres: float = 0.01
    log_mass: float = 0.3
    friction: float = 0.2
    bounce: float = 0.2
    speed: float = 0.1
    spin: float = 1.0
    position: float = 0.01
    rotation: float = 0.03
    seed: int = 0
