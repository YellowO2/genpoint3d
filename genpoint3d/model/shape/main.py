"""Step 3: complete a rigid body's shape, as a mesh in convex pieces."""

from genpoint3d.model.shape.Body import Body
from genpoint3d.model.shape.grid.main import grid
from genpoint3d.model.shape.mesh import mesh
from genpoint3d.model.shape.pieces import pieces
from genpoint3d.model.shape.Shape import Shape
from genpoint3d.model.shape.ShapeLayers import ShapeLayers


def shape(body: Body, layers: ShapeLayers, seed):
    return shape_from_grid(grid(body, layers, seed))


def shape_from_grid(made_grid):
    vertices, faces = mesh(made_grid)
    return Shape(vertices, faces, pieces(vertices, faces))
