"""Step 4: refine the world in rounds until its play matches the video."""

from genpoint3d.engine.moving_bodies import moving_bodies
from genpoint3d.engine.Rounds import Rounds
from genpoint3d.engine.Search import Search
from genpoint3d.engine.Seen import Seen
from genpoint3d.engine.Simulator import Simulator
from genpoint3d.engine.varied import VALUES, varied
from genpoint3d.engine.version_gap import version_gap
from genpoint3d.engine.World import World


def engine(world: World, seen: Seen, search: Search) -> World:
    simulator = Simulator(world)
    bodies = moving_bodies(seen, search)
    rounds = Rounds(VALUES * len(bodies), search)
    while rounds.going():
        versions = [varied(world, bodies, step, search) for step in rounds.draw()]
        rounds.keep([version_gap(simulator, version, seen) for version in versions])
    return varied(world, bodies, rounds.best(), search)
