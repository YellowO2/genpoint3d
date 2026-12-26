# PrimitiveAnything

Source: arXiv 2505.04622 (SIGGRAPH 2025), TeX in source/. Read: data, tables, limits. Code, weights and test set out, GPL-3.0; the Hugging Face card holds under 1,000 test samples, the full 120K training set was not found.

Points of a whole object in, a list of boxes, elliptic cylinders and ellipsoids out, one at a time.

- HumanPrim: 120K objects split by hand; 30.9 shapes on average, 144 at most; 85.2% boxes, 11.8% cylinders, 3.0% ellipsoids.
- Voxel IoU 0.484 at 32^3 on its own test, against EMS 0.338 and Marching Primitives 0.201; but SuperFit's and Light-SQ's tables put it far below fitting (34.6 against 88.7; 0.442 against 0.861).
- Score: chamfer, EMD, Hausdorff, voxel IoU against the mesh.

For us: how people choose shapes, mostly boxes, and about 31 per object.
