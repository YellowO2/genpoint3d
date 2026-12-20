# LiDPM (2504.17791)

Vanilla DDPM for LiDAR completion, no distillation. It starts at partial noise (t0 = 300) from the observed scan, like SDEdit, and uses a DPM-Solver. CFG gamma 6, K = 10 point duplication.

Numbers (SemanticKITTI): table benchmark, refined CD 0.377 (LiDiff 0.376), IoU 0.5/0.2/0.1 = 36.6/25.8/14.9 versus 32.4/23.0/13.4.
Ablation (a), start t0, CD diffusion only: 1000: 0.600; 500: 0.437; 300: 0.439; 100: 0.474; 50: 0.490.
Ablation (b), DPM-Solver steps: 50: 0.437; 20: 0.428; 10: 0.443; 5: 0.447.

For us: the t0 sweep is the SDEdit trade-off (too low keeps the input but cannot fill; too high loses the input). Five to ten steps cost little with a solver and no distillation.
Read: method, results, ablation tables.
