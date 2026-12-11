"""Step 4: a version of the world, its moving bodies moved by a step."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from genpoint3d.engine.Search import Search
from genpoint3d.engine.World import World

VALUES = 15


def varied(world: World, bodies, step, search: Search) -> World:
    scale = np.array([search.log_mass, search.friction, search.bounce, *[search.speed] * 3, *[search.spin] * 3, *[search.position] * 3, *[search.rotation] * 3])
    out = list(world.bodies)
    for i, change in zip(bodies, np.reshape(step, (-1, VALUES)) * scale):
        body = out[i]
        ratio = np.exp(change[0])
        turn = Rotation.from_rotvec(change[12:15]).as_matrix()
        centre = body.pose[:3, :3] @ body.centre_of_mass + body.pose[:3, 3]
        pose = np.eye(4)
        pose[:3, :3] = turn @ body.pose[:3, :3]
        pose[:3, 3] = centre + change[9:12] + turn @ (body.pose[:3, 3] - centre)
        out[i] = replace(body, mass=body.mass * ratio, inertia_about_centre=body.inertia_about_centre * ratio,
                         friction=float(np.clip(body.friction + change[1], 0.0, 2.0)), bounce=float(np.clip(body.bounce + change[2], 0.0, 1.0)),
                         centre_speed=body.centre_speed + change[3:6], spin=body.spin + change[6:9], pose=pose)
    return replace(world, bodies=tuple(out))
