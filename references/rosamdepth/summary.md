# RoSAMDepth (23 Dec 2026)

arXiv 2610.38587. TeX read in parts.

What it is: self-supervised driving depth. In training, the depth decoder's features are pulled to the mean of their SAM segment and pushed from other segments (SRC). Reason given: class segmentation "cannot distinguish instances within the same class, which may have drastically different depths".

- nuScenes ablation, AbsRel, the rest of the method without and with SRC: night 0.1673 to 0.1667, rain 0.1249 to 0.1236.
- The same pull on the depth itself instead of the features is worse than nothing: 0.1694 and 0.1261.
- Poles: "finer delineation of poles and street signs", in a picture, no number.
