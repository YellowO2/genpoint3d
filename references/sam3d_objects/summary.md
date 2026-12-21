# SAM 3D Objects, speed and shape quality (2511.16624)

Geometry: 1.2B mixture-of-transformers flow. Texture and refinement: 600M sparse latent flow. Shortcut-model distillation: 1 step or 4 steps give 38x and 10x faster than 25 steps with CFG (appendix). Texture is not distilled in the release. Weights gated, SAM License. Seconds per object are not given in the TeX.

Shape, SA-3DAO (1K artist meshes), F1@0.01 / vIoU / Chamfer / EMD: SAM 3D 0.2344 / 0.2311 / 0.0400 / 0.1211; TripoSG 0.1533 / 0.1445 / 0.0844 / 0.2057; HY3D-2.0 0.1574 / 0.1504 / 0.0866 / 0.2049; HY3D-2.1 0.1399 / 0.1266 / 0.1126; TRELLIS 0.1475 / 0.1392 / 0.0902; Direct3D-S2 0.1513 / 0.0962; Hi3DGen 0.1629 / 0.0937.
