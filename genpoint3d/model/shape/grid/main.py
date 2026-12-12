"""Step 3.1: a body's 64^3 grid, coarse stage then fine stage."""

from genpoint3d.model.shape.Augment import Augment
from genpoint3d.model.shape.Grid import Grid
from genpoint3d.model.shape.ShapeLayers import ShapeLayers
from genpoint3d.model.shape.tools.cubes import coarse_cube, fine_cube
from genpoint3d.model.shape.tools.stage_input import stage_input


def grid(body, layers: ShapeLayers, seed):
    coarse = coarse_cube(body.points)
    fine = fine_cube(coarse, layers.sample("coarse", stage_input(body, coarse, Augment.none()), seed))
    return Grid(layers.sample("fine", stage_input(body, fine, Augment.none()), seed + 1), fine)
