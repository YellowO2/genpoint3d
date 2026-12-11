# VGGT-Omega

Source: arXiv 2605.15195, CVPR 2026 oral

What it does

Feed-forward camera and depth from video; up to scale, not metric.

Details, copied from the old README

- VGGT-Omega (arXiv 2605.15195, CVPR 2026 oral, 1B weights gated on Hugging Face, licence not stated): Table 2 video depth AbsRel / delta1, Sintel 0.094 / 89.9 (1B), DA3 0.118 / 86.1, Pi3 0.144 / 82.5, MegaSaM 0.207 / 74.1; TUM-Dynamic 0.040 vs DA3 0.049, MegaSaM 0.083. Table 1 pose AUC@3 degrees, Sintel 35.5 vs MegaSaM 22.5, DA3 16.2; TUM-Dynamic 30.0 vs 15.4, 20.8. Scale is per-sequence fitted, not metric. Memory on an A100 at 624x416: 13.4 GB at 100 frames, 43 GB at 500; one 80 GB A100 holds about 1,250 frames; about 50 times faster than MegaSaM.

Quotes (via the page summaries, not checked in the PDFs): "temporal inconsistency is largely driven by frame-to-frame scale-shift instability" (DyFN, Section 1). "We assume the model can learn to estimate depth for dynamic pixels" (VGGT-Omega, Appendix A.4). "the model's performance drops significantly in the presence of strong motion blur" (VGGT-Omega, Appendix C). Aria glasses move fast and blur, so this one matters.

For our design

Best up to scale on depth and camera; first test on the 12 ADT clips is VGGT-Omega in one pass with a scale fitted to Depth Pro 2. See the depth-and-camera search in README.md.

How much was read

Tables 1, 2 and appendices A to C as HTML through a summariser (5 Dec 2026); numbers not checked in the PDF.
