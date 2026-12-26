# SuperFit

Source: arXiv 2512.09201, TeX in source/. Read: experiments and tables. Code out. Input is a clean mesh, fitted, not learned.

- Main table, 3DGen-Prim / Toys4K: IoU 88.7 / 89.9 with 24.0 / 23.7 shapes. Marching Primitives (superquadrics) 82.7 / 80.6 with 43.0 / 30.6. PrimitiveAnything 34.6 / 36.8 with 19.8 / 19.1.
- Shape kinds with the same fitter (its representation ablation), IoU and number: boxes only 82.3 with 20.5; superquadrics 76.5 with 18.2; their SuperFrustum 87.2 with 18.7; with smooth joins 88.4 with 21.5.

For us: with about 20 shapes per object the kind matters less than expected; boxes alone beat superquadrics; one 8-number shape that covers cylinders, cones, bent and tapered bars is best.
