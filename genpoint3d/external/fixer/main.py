"""Step 3: complete a rigid body's shape, as a mesh in convex pieces."""

from genpoint3d.external.fixer.Body import Body
from genpoint3d.external.fixer.grid.main import grid
from genpoint3d.external.fixer.mesh import mesh
from genpoint3d.external.fixer.pieces import pieces
from genpoint3d.external.fixer.Shape import Shape
from genpoint3d.external.fixer.ShapeLayers import ShapeLayers


def shape(body: Body, layers: ShapeLayers, seed):
    return shape_from_grid(grid(body, layers, seed))


def shape_from_grid(made_grid):
    vertices, faces = mesh(made_grid)
    return Shape(vertices, faces, pieces(vertices, faces))
