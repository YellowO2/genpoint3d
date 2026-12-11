"""Step 3: complete a rigid body's shape, as a mesh in convex pieces."""

from genpoint3d.shape.Body import Body
from genpoint3d.shape.grid.main import grid
from genpoint3d.shape.mesh import mesh
from genpoint3d.shape.pieces import pieces
from genpoint3d.shape.Shape import Shape
from genpoint3d.shape.ShapeLayers import ShapeLayers


def shape(body: Body, layers: ShapeLayers, seed):
    return shape_from_grid(grid(body, layers, seed))


def shape_from_grid(made_grid):
    vertices, faces = mesh(made_grid)
    return Shape(vertices, faces, pieces(vertices, faces))
