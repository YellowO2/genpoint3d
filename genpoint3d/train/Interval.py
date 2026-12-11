from dataclasses import dataclass


@dataclass
class Interval:
    step: int
    train_loss: float
    vis_loss: float | None
