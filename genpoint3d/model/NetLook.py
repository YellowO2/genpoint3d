"""Step 3 look over a clip, by the network: 3D-Fixer's find at a body's first sight, then the look's one pass on every frame it shows in."""

import numpy as np
import torch

from genpoint3d.model.shape.Augment import Augment
from genpoint3d.model.shape.Body import FEATURE_SIZE, Body
from genpoint3d.model.shape.Cube import Cube
from genpoint3d.model.shape.EmptyCells import RESOLUTION
from genpoint3d.model.shape.FrameEmpty import FrameEmpty
from genpoint3d.model.shape.load_stage import load_stage
from genpoint3d.model.look import attach, look_conditions, look_start, looked
from genpoint3d.model.rollout import placed, seen_points
from genpoint3d.model.shape.ShapeLayers import ShapeLayers
from genpoint3d.model.shape.tools.cubes import EmptyShape, coarse_cube, fine_cube
from genpoint3d.model.shape.tools.stage_input import stage_input

SEED = 0


def reach_of(side):
    return side / RESOLUTION * np.sqrt(3) / 2


def body_at(saved, t, points, to_body, feature, side, shown):
    empty = FrameEmpty(np.asarray(saved["depth"][t]), saved["intrinsics"], saved["world_to_cam"][t] @ np.linalg.inv(to_body), reach_of(side))
    return Body(points @ to_body[:3, :3].T + to_body[:3, 3], feature, empty, np.asarray(saved["frames"][t]), shown)


class NetLook:
    def __init__(self, weights, coarse, look, first_sight, sees_latent):
        self.layers = ShapeLayers(weights, image=True).cuda()
        load_stage(self.layers, coarse, False)
        attach(self.layers, first_sight, sees_latent)
        load_stage(self.layers, look, False)
        self.first_sight, self.device = first_sight, next(self.layers.decoder.parameters()).device

    def on(self, saved):
        self.saved, self.bodies, self.generator = saved, {}, torch.Generator(self.device).manual_seed(SEED)
        return self

    def find(self, k, first, points, shown):
        feature = np.zeros(FEATURE_SIZE, np.float32)
        coarse = coarse_cube(points)
        body = body_at(self.saved, first, points, np.eye(4), feature, coarse.side, shown)
        try:
            fine = fine_cube(coarse, self.layers.sample("coarse", stage_input(Body(body.points, feature, body.empty), coarse, Augment.none()), SEED))
        except EmptyShape:
            return None
        inputs = stage_input(body, fine, Augment.none())
        batch = {name: value[None] for name, value in vars(inputs).items()} | {"first": inputs.instance[None]}
        cells = self.layers.sampled("fine", look_conditions(self.layers, batch, self.device, self.first_sight), SEED + 1)
        if not cells.any():
            return None
        self.bodies[k] = {"latent": self.layers.encode(torch.from_numpy(cells)[None, None].to(self.device)), "first": inputs.instance}
        return placed(np.eye(3), fine.centre), fine.side

    @torch.no_grad()
    def look(self, bodies):
        items = []
        for asked in bodies:
            points, shown = seen_points(self.saved, asked["k"], asked["t"])
            body = body_at(self.saved, asked["t"], points, np.linalg.inv(asked["played"]), asked["feature"], asked["side"], shown)
            items.append(vars(stage_input(body, Cube(np.zeros(3), asked["side"]), Augment.none())) | {"first": self.bodies[asked["k"]]["first"]})
        batch = {name: torch.stack([item[name] for item in items]) for name in items[0]}
        latent = torch.cat([self.bodies[asked["k"]]["latent"] for asked in bodies])
        _, out = looked(self.layers, *look_start(latent, self.generator), look_conditions(self.layers, batch, self.device, self.first_sight))
        out = {name: value.double().cpu().numpy() for name, value in out.items()}
        return [{name: out[name][i] for name in ("turn", "move", "speed", "spin")} for i in range(len(bodies))]
