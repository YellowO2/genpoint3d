# UNITE (23 Dec 2026)

arXiv 2512.14364. TeX read.

What it is: VGGT with a head for kind (OpenSeg features averaged inside SAM segments) and a head for which object (512 numbers, pull and push with a margin, SAM masks merged in 3D), both held the same across views.

- Geometry, table depth_ablation in the appendix, ScanNet, 10,000 steps, AbsRel / delta 1.25: VGGT as released 0.260 / 63.31; tuned on geometry 0.256 / 63.52; geometry and kind 0.251 / 63.77. The authors: "margins are still relatively small".
- That test adds the kind losses. The object loss is not tested on depth.
- ScanNet instance AP 13.2, IGGT 12.3, PanSt3R 11.4.
- Indoor only. Nothing on thin things.
