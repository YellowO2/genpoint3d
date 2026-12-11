"""Step 2, network output: each body's motion per frame about its centre of mass."""

from dataclasses import dataclass

import torch

from genpoint3d.train.tools.kabsch import turn_vector
from genpoint3d.train.tools.world import World


@dataclass
class Motion:
    position: torch.Tensor
    rotation: torch.Tensor
    speed: torch.Tensor
    spin: torch.Tensor
    first: torch.Tensor

    @classmethod
    def from_poses(cls, position: torch.Tensor, rotation: torch.Tensor, first: torch.Tensor, fps: float) -> "Motion":
        position, rotation = position.double(), rotation.double()
        step = torch.zeros_like(position[:1])
        speed = torch.cat([step, (position[1:] - position[:-1]) * fps])
        spin = torch.cat([step, turn_vector(rotation[1:] @ rotation[:-1].transpose(-1, -2)) * fps])
        return cls(position, rotation, speed, spin, first)

    @classmethod
    def of_bodies(cls, bodies, b: int, fps: float) -> "Motion":
        turn = bodies.turn[b]
        position = (turn @ bodies.centre[b][None, :, :, None])[..., 0] + bodies.shift[b]
        return cls.from_poses(position, turn, bodies.fitted[b].float().argmax(0), fps)

    @classmethod
    def of_world(cls, world: World, metres_per_unit: float, fps: float) -> "Motion":
        return cls.from_poses(world.centre * metres_per_unit, world.turn, world.first, fps)
