# Parallel Scheduled Sampling (1906.04331)

Read whole main text (method, Algorithm 2, Table MultiWOZ, CIFAR-10, summarization, WMT). No code.

What it does: K passes. Pass 1 is a teacher-forced forward over all positions in parallel; its sampled outputs are mixed per position with gold (own prediction with probability p) to give the next pass's inputs; the final pass is the training pass. Positions t < k are copied from the previous pass.

Gradients: the paper does not state it; the sampled tokens are discrete, so the earlier passes cannot carry gradient. Loss is computed only on the final pass.

Numbers (MultiWOZ, 1M-param Transformer, 50k steps, Table multiwoz): teacher forcing 14.11 BLEU, 47 steps/s. Sequential SS (p 0.25) 14.35, 0.13 steps/s. Parallel SS p 0.5, 1 pass, 14.55 mean, 35 steps/s (about 25% slower than TF, "two orders of magnitude" faster than sequential). Passes 2, 3, 5, 7, 10 give 27, 23, 17, 14, 10 steps/s and BLEU 14.60, 14.32, 14.33, 14.56, 14.55: more passes cost linearly and do not help. p 1.0 collapses (5.63). Warm-up of teacher forcing 40k of 50k steps was best (14.73); exp, linear, sigmoid schedules similar.
CIFAR-10: 1 pass, p 0.5, FID -20%, IS +13.8%. Summarization: 1 pass, p 0.5, first 50% steps pure teacher forcing. WMT En-De: no gain (28.74 vs 28.57).
Quotes: "single pass ... approximately 25% slower than teacher-forced training"; "a single pass with 50% ... sufficient".

For us: the standard cheap recipe is one extra no-grad parallel pass from true history, mix 50/50, train on the mix. Our case differs: in a pose tracker, "history" is the previous pose, and one parallel pass starting from true previous poses gives only one-step-error predictions, not accumulated drift. Real drift needs sequential passes (K near the clip length, per the convergence proof Section 3), so cheap parallel passes only approximate it.
