# LiP-Map

Source: arXiv 2602.01296, TeX in source/. Code: github.com/calmke/LiPMAP (no licence). Read: method, main tables, limits.

Learnable planes whose edges are tied to 2D line segments, fitted together from posed pictures and one-picture depth and normals (Metric3Dv2, Omnidata). Static scenes, fitted per scene.

Numbers (table scannet1, 5 mm threshold): line F-score 0.443 to 0.474 on 50 ScanNetV2 rooms, LIMAP 0.114 to 0.216; 0.364 to 0.400 on 30 ScanNet++ rooms, LIMAP 0.038 to 0.077. Accuracy about 7 to 9 cm. About 332 to 444 s a scene.

"planar primitive can average the depth error of each region". Fence railings and street lamps are shown with VGGT poses and depth, pictures only. Limits: doubled lines, weaker on things that are not flat.

For us: straight lines out of wobbly depth, code out. No numbers on streets or poles.
