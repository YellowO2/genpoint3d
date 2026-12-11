from dataclasses import dataclass


@dataclass
class Report:
    step: int
    train_loss: float
    scores: dict
