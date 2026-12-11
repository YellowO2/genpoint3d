"""Step 4: how far a version plays from the video, endless if it blows up."""

import logging

import numpy as np

from genpoint3d.engine.tools.gap import gap
from genpoint3d.engine.Seen import Seen
from genpoint3d.engine.Simulator import Simulator
from genpoint3d.engine.Unstable import Unstable
from genpoint3d.engine.World import World


def version_gap(simulator: Simulator, version: World, seen: Seen):
    try:
        return gap(simulator.play(version, len(seen.tracks)), seen)
    except Unstable as broken:
        logging.warning("unstable version left out of the search: %s", broken)
        return np.inf
