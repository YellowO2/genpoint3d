# HIST3R

Source: arXiv 2611.12011

What it does

Online 3D reconstruction compared with offline VGGT.

Details, copied from the old README

- HIST3R (arXiv 2611.12011, appendix Table 7), camera ATE after Sim(3), offline VGGT vs online, Sintel 50 frames / TUM-dynamics 90 / ScanNet 90: VGGT 0.172 / 0.012 / 0.035; CUT3R 0.213 / 0.046 / 0.099; TTT3R 0.201 / 0.028 / 0.064; StreamVGGT 0.251 / 0.061 / 0.161; HIST3R 0.195 / 0.023 / 0.057. Offline MonST3R 0.111 and Easi3R 0.110 beat VGGT on Sintel. Quote: online methods "creating an inherent gap". StreamVGGT and VGGT run out of memory on 7-Scenes sequences; only CUT3R-type and InfiniteVGGT run long.

For our design

Online methods still trail offline ones on camera ATE.

How much was read

PDF text, Table 7 and appendix (5 Dec 2026).
