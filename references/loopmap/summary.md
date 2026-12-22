# LoopMap (arXiv 2612.10865, Meta)

Loops a pretrained VGGT-Omega: the hidden state goes round again, fused with the image encodings at every pass.

Numbers, AUC@5 (table loop3d_ablation):
- 1, 4, 32 passes: 58.7, 67.6, 67.7
- one pass, 4x deeper, same compute: 61.6 stacked, 62.1 interleaved, 60.4 shared weights
- loop from layer 12: 66.7 at 4; from layer 23: 59.5; camera heads only: 59.4 (59.5 at 1)
- state replaces the image encodings instead of being fused with them: 54.4 at 4, 21.7 at 32

"accuracy of LoopMap stems from iterative refinement rather than capacity" (ablation).

For us: what is looped is hidden state, not a rendered output, and the score is camera pose, not objects. Heads-only looping gained nothing there.

Read: ablation tables and text, replay-start supplement. Not the whole paper, not the code.
