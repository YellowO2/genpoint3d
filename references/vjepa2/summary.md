# V-JEPA 2 (action-conditioned predictor, V-JEPA 2-AC)

Source: Assran et al., arXiv 2506.09985. TeX in vjepa2/source/.

What it does

A 300M block-causal predictor on a frozen ViT-g encoder, post-trained on robot video with actions to predict the next frame features; used for planning.

Key numbers

- Loss (main.tex, lines 350-400): L = L_teacher-forcing (T=15 steps, L1 in feature space) plus L_rollout (T=2, L1; one recurrent step is differentiated). 16-frame clips at 4 fps.
- No rollout-length ablation in the text read. Error accumulation is noted for long-horizon planning.

For our design

The smallest example of mixing both: parallel teacher forcing plus a short own-rollout term (two steps). A two-step rollout loss is cheap and keeps most training parallel.

How much was read

Method and post-training sections (13 Dec 2026); no ablation found for rollout length.
