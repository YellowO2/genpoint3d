"""Step 3 test: complete one Kubric body and score it and its hull."""

import time

from genpoint3d.external.fixer.Evaluation import Evaluation
from genpoint3d.evaluate.shape.hull import hull
from genpoint3d.evaluate.shape.score import score, surface
from genpoint3d.external.fixer.grid.main import grid
from genpoint3d.external.fixer.main import shape_from_grid
from genpoint3d.external.fixer.ShapeLayers import ShapeLayers
from genpoint3d.external.fixer.tools.true_mesh import true_mesh


def evaluate(example, layers: ShapeLayers, gso_home, seed):
    true = surface(*true_mesh(example.asset, example.size, gso_home))
    start = time.time()
    made_grid = grid(example.body, layers, seed)
    grid_seconds = time.time() - start
    made = shape_from_grid(made_grid)
    seen = example.body.points
    return Evaluation(score(surface(made.vertices, made.faces), true, seen, example.size), score(surface(*hull(seen)), true, seen, example.size), made, grid_seconds)
