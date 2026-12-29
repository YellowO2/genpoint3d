from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from genpoint3d.model.shape_slots import superfrustum, turn_from_6d

MOVES = {"add": 17, "remove": 0, "slide": 2, "push": 1, "turn": 3, "stretch": 3, "press": 5, "done": 0}
LEAST = torch.tensor([0, 0, 0, -1, 0])
MOST = torch.tensor([1, torch.inf, 2, 1, 1])


# box: The scene so far: a list of simple shapes, in the first camera's frame and Pi4's unit of that photo
@dataclass
class Scene:
    knobs: torch.Tensor
    turns: torch.Tensor
    middles: torch.Tensor
    colours: torch.Tensor
    sure: torch.Tensor
    there: torch.Tensor

    def distance(self, points):
        own = torch.einsum("psi,sij->psj", points[:, None] - self.middles, self.turns)
        return superfrustum(own, self.knobs).masked_fill(~self.there, torch.inf)

    def changed(self, shape, **rows):
        return replace(self, **{name: torch.cat([old[:shape], row[None].to(old), old[shape + 1:]]) for name, old in vars(self).items() if (row := rows.get(name)) is not None})


# box: One move of the player
@dataclass
class Move:
    name: str
    shape: int
    amounts: torch.Tensor
    camera: torch.Tensor
    sure: torch.Tensor
    pointed_at: torch.Tensor


def empty_scene():
    return Scene(torch.zeros(0, 8), torch.zeros(0, 3, 3), torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0), torch.zeros(0, dtype=torch.bool))


def turned_by(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3)))


def sized(knobs, by):
    return torch.cat([knobs[:3] * by, knobs[3:4], knobs[4:5] * by, knobs[5:]])


def added(scene, move):
    knobs, turn, middle = move.amounts.split([8, 6, 3])
    rows = Scene(knobs, turn_from_6d(turn), middle, torch.full((3,), 0.7), move.sure, torch.tensor(True))
    return Scene(**{name: torch.cat([old, getattr(rows, name)[None].to(old)]) for name, old in vars(scene).items()})


# box: Do one move on the scene
def apply(scene, move):
    amounts, shape = move.amounts, move.shape
    assert amounts.shape == (MOVES[move.name],), (move.name, amounts.shape)
    if move.name == "done":
        return scene
    if move.name == "add":
        assert shape == len(scene.there), (shape, len(scene.there))
        return added(scene, move)
    assert 0 <= shape < len(scene.there) and scene.there[shape], shape
    knobs, turn, middle = scene.knobs[shape], scene.turns[shape], scene.middles[shape]
    right_and_down, eye = move.camera[:3, :2], move.camera[:3, 3]
    match move.name:
        case "remove":
            return scene.changed(shape, there=torch.tensor(False))
        case "slide":
            rows = dict(middles=middle + right_and_down @ amounts * knobs[:3].amax())
        case "push":
            by = amounts.exp()
            rows = dict(knobs=sized(knobs, by), middles=eye + (middle - eye) * by)
        case "turn":
            rows = dict(turns=turn @ turned_by(amounts))
        case "stretch":
            rows = dict(knobs=torch.cat([knobs[:3] * amounts.exp(), knobs[3:]]))
        case "press":
            in_size = F.one_hot(torch.tensor(1), 5).to(knobs) * (knobs[:3].amin() - 1) + 1
            pressed = knobs[3:] + amounts * in_size
            rows = dict(knobs=torch.cat([knobs[:3], pressed.clamp(LEAST.to(knobs), MOST.to(knobs))]))
    return scene.changed(shape, sure=move.sure, **rows)
