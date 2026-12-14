# Scheduled Sampling for Transformers (1906.07651)

Read whole paper (short). No code.

Two decoder passes sharing weights: pass 1 on gold gives predictions; mix them with gold per position with a teacher-forcing probability that decays linearly over training; pass 2 on the mix is the loss. Same idea as Parallel SS with K=2 in the sense of one extra pass.

Gradients: loss through pass 2 only is the good setting. Backprop through pass 1 as well (differentiable SS) is much worse (Table results: DE-EN dev 27 to 33 vs about 35 BLEU baseline 35.05); text: performance "starts degrading too early".
Results (DE-EN test, JA-EN test): baseline 29.62, 19.46; Gumbel softmax mix alpha 10 no-backprop 29.58, 20.87; argmax mix 20.57 (bad). Small gains only.
Quote: schedules that fall fast make "performance ... degrade too fast"; linear decay best.

For us: supports detaching the own-prediction pass; keep early training mostly on true inputs.
