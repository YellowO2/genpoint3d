# QGS: curved splats instead of flat ones

2411.16392, ICCV 2025. Read 26 Dec 2026 from TeX: tables, ablation, the ray hit. Code out (github.com/will-zzy/QGS, own licence); fitted per scene, so no weights.

Each splat is a paraboloid that can go flat, a bowl or a saddle; depth is where the ray hits it, solved in closed form. When it is nearly flat the usual solution breaks (the squared term goes to 0), so below 1e-6 they switch to the flat solution.

| | flat | curved |
| --- | --- | --- |
| Tanks and Temples F1, same method, thickness held at 0.001 (ablation) | 0.37 | 0.45 |
| DTU chamfer, mm, 2DGS against QGS without the multi-view loss | 0.80 | 0.71 |

Splats are not grouped: many small ones, each free. No number on thin things.
UrbanQGS (github.com/anidealeft/UrbanQGS, README only, no paper found) uses it on cities from drones.

For us: curved beats flat with the rest the same, and the ray hit is solved and cheap. It is a fit to many views, not a network's output.
