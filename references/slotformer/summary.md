# SlotFormer

Source: arXiv 2210.05861

What it does

Burn-in then autoregressive rollout over object slots.

Details, copied from the old README

- SlotFormer (arXiv 2210.05861, HTML): burn-in then autoregressive rollout. OBJ3D burn-in 3 / 4 / 6 / 8: LPIPS 0.093 / 0.088 / 0.080 / 0.082; Physion accuracy improves with more observed frames. Rollout 44 steps; "Error accumulation is a key issue in long-term generation"; training on its own slots rather than true ones helps (LPIPS 0.080 vs 0.106 with teacher forcing). On OBJ3D PredRNN (33.68 PSNR) beats SlotFormer (32.40) on PSNR but not LPIPS (0.12 vs 0.08).

For our design

More observed frames help; error accumulates over long rollouts.

How much was read

HTML (5 Dec 2026).
