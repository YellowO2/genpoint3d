"""Step 3.2: cut a mesh into the convex pieces the engine collides."""

import coacd
import numpy as np

THRESHOLD, MCTS_ITERATIONS, MOST_PIECES = 0.03, 50, 32

coacd.set_log_level("error")


def pieces(vertices, faces):
    parts = coacd.run_coacd(coacd.Mesh(vertices, faces), threshold=THRESHOLD, preprocess_mode="on", mcts_iterations=MCTS_ITERATIONS,
                            max_convex_hull=MOST_PIECES, seed=0)
    return [np.asarray(part_vertices) for part_vertices, _ in parts]
