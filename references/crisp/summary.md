# CRISP

Source: arXiv 2512.14696, ICLR 2026, TeX in source/ (read iclr2026_conference.tex). Code: github.com/Z1hanW/CRISP-Real2Sim (192 stars, Dec 2026). Page: crisp-real2sim.github.io.

What it does

A monocular video of a person in a scene becomes a simulation: the scene as about 50 convex planar cuboids, the person as a humanoid tracked by an RL policy in Isaac Gym (120 Hz).

Static scene

- Cameras and per-frame pointmaps from MegaSaM; metric scale from the human body (GVHMR SMPL).
- Planes: k-means on normal maps, DBSCAN to split regions, a temporal merge with UFM flow; a RANSAC plane per region, made a cuboid 0.05 m thick.
- Hidden support surfaces (a seat under the person) completed from predicted human-scene contact.
- Assumes the scene does not move.

Numbers (main table, EMDB and PROX, all clips)

| Scene geometry | Sim success | FPS | CD bi | CD one-way | Non-penetration | RL success |
|---|---|---|---|---|---|---|
| VideoMimic dense mesh | 44.8% | 16K | 0.337 | 0.311 | 0.906 | 50.0% |
| TSDF mesh | 75.9% | 15K | 0.178 | 0.222 | 0.925 | 77.8% |
| NKSR mesh | 79.3% | 16K | 0.163 | 0.187 | 0.937 | 75.0% |
| Planar primitives | 93.1% | 23K | 0.187 | 0.174 | 0.947 | 93.8% |

Dense noisy meshes make the humanoid trip; planes are clean and about 43% faster to simulate. Failure of motion tracking drops from 55.2% to 6.9%.
