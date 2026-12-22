"""Step 3.1: a body's 64^3 grid, coarse stage then fine stage."""

from genpoint3d.external.fixer.Augment import Augment
from genpoint3d.external.fixer.Grid import Grid
from genpoint3d.external.fixer.ShapeLayers import ShapeLayers
from genpoint3d.external.fixer.tools.cubes import coarse_cube, fine_cube
from genpoint3d.external.fixer.tools.stage_input import stage_input


def grid(body, layers: ShapeLayers, seed):
    coarse = coarse_cube(body.points)
    fine = fine_cube(coarse, layers.sample("coarse", stage_input(body, coarse, Augment.none()), seed))
    return Grid(layers.sample("fine", stage_input(body, fine, Augment.none()), seed + 1), fine)
