# Fus3D (2603.25827)

One signed distance grid in one pass from several pictures without cameras, under 3 s. Learned 3D grid questions read the middle notes of VGGT (tuned with LoRA), skipping its depth head. Corrected 28 Dec 2026: earlier noted here as whole scenes; it is trained and tested on single things (about 17K from Objaverse, and DTU), not rooms. One still surface, no separate shapes. Code lorafib/fus3d, licence "other".

Why skip depth, by its authors: the depth heads drop what the notes know of unseen parts, and per-picture errors add up.

Numbers: 8 views, 170 Objaverse things, against a tuned VGGT with depth fusion: F 0.83 to 0.80, strict F 0.51 to 0.43, signed distance error 0.004 to 0.023; EMD is worse, 0.019 to 0.014. DTU Chamfer 2.43, UFORecon 3.42. Unseen places come out plausible but over-smoothed.

Read: method, tables and limits from TeX.
