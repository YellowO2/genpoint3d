"""Step 3 test, the dumb baseline: the convex hull of the seen points."""

import trimesh


def hull(points):
    made = trimesh.convex.convex_hull(points)
    return made.vertices, made.faces
