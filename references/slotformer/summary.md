# SlotFormer

Source: arXiv 2210.05861 (TeX read), code in repo/

What it does

A frozen slot parser (SAVi or STEVE) gives N slots per frame. One Transformer encoder reads all T*N slot tokens at once, with a temporal-only sinusoidal position code (no slot-order code, so slots are permutation equivariant). It predicts the next frame's N slots in parallel as a residual on the last slots. Rollout is autoregressive over a sliding window of the last history_len frames.

Key numbers

- Slot to slot: every token attends to every token across all history frames (one joint encoder, no separate object and interaction attention). Section 3, method.
- History: OBJ3D burn-in 3 / 4 / 6 / 8 frames gives LPIPS 0.093 / 0.088 / 0.080 / 0.082 (ablation table, Section 4). Physion accuracy rises with more observed frames.
- Training: the model rolls out on its own predictions and is trained on that; teacher forcing gives LPIPS 0.106 vs 0.080 (ablation table). OBJ3D config: 6 burn-in plus 10 rollout frames per sample (code: slotformer_obj3d_params.py), test rollout 44 steps.
- Loss: slot MSE (weight 1) plus image reconstruction through the frozen decoder (weight 1). Invalid frames of short videos are masked (slotformer.py, calc_train_loss).
- Size and cost: 4 layers, 8 heads, d_model = slot size = 128, ffn 4x, pre-norm. lr 2e-4, 5% warmup, batch 128 over 4 GPUs, 200 epochs (about 160k steps). No parameter count given in the paper.
- Background: SAVi gives one of the slots to the background and it is rolled forward like any other slot. No special handling. The appendix attention maps show the background slot is attended much less than the objects.
- PredRNN beats it on PSNR (33.68 vs 32.40) but not LPIPS (0.12 vs 0.08).

Quotes

- "Error accumulation is a key issue in long-term generation" (Section 4)

For our design

Own-rollout training matters (0.106 to 0.080). A few more burn-in frames help, then it flattens. The background is one more slot in the same transformer. It has no hidden-frame handling: slots come from the image every frame, and the model is never asked to predict across blackouts.

How much was read

TeX: method, experiments and ablations, appendix hyperparameters and attention maps, plus the config and slotformer.py in repo. Not read: appendix Physion per-scenario table and baseline sections.
