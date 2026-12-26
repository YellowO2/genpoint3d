# RAFT-3D: pixels softly grouped, one motion per group

2012.00726, CVPR 2021. Read 26 Dec 2026 from TeX: method, main and ablation tables. Code out, BSD-3.

It is about motion, not surfaces, but it is the soft grouping done. Every pixel gives a vector; how alike two vectors are (2 times the sigmoid of minus their squared distance, 0 to 1) is how much the two pixels count in each other's fit. A least-squares layer then solves each pixel's rigid motion from its neighbours, weighted so. The vectors learn from true 3D motion only: it "does not need any supervision of object boxes or masks".

| FlyingThings3D, 3D motion within 5 cm | |
| --- | --- |
| RAFT giving 3D motion per pixel, no groups (main table) | 36.2% |
| RAFT-3D (main table) | 87.8% |
| fit over neighbours within 8 pixels (ablation) | 38.7% |
| within 256 pixels | 87.1% |
| the whole picture | 83.2% |

The first two rows differ in more than the grouping.

For us (inference): the same layer with a surface in place of a motion is the soft tag; nobody was found doing it.
