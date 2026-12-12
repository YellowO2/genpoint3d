from dataclasses import dataclass


@dataclass
class Losses:
    method: float
    visibility: float = 0.0
    centre: float = 0.0
