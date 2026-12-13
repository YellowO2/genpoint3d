ZoomTrack (arXiv 2310.10071): non-uniform resizing of the search crop, so the target gets more pixels at the same input size.

Ablation (main.tex, ablationResize), LaSOT / TNL2K: uniform 256 gives 69.5 / 55.5; uniform 320 gives 69.9 / 56.1; FOVEA 256 gives 67.6 / 54.2; ZoomTrack 256 gives 70.2 / 56.5. Average target size in the resized search crop rises from 2.7 to 4.9 (as read).
Meaning: more pixels on the target at fixed cost beats a plain larger input; a bad zoom (FOVEA) hurts.
Read: ablation section only. No code read.
