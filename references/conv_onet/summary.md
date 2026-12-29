# Convolutional Occupancy Networks (Peng et al., ECCV 2020)

Source: https://arxiv.org/abs/2003.04618

Noisy points in, occupancy out. The code is laid on three planes or a 3D grid, and a spot reads the code at its own place, not one code for the whole shape.

| test, overlap | one code (ONet) | three planes | grid |
|---|---|---|---|
| ShapeNet shapes | .761 | .884 | .870 (32^3) |
| made-up rooms, 5,000 | .475 | .805 | .849 (64^3) |

Taught on made-up rooms, tested on real ScanNet rooms, F: one code .390, 64^3 grid .886.

For us: a code with a place holds and follows new surfaces far better, but its input is points.

Read: the TeX, method and tables.
