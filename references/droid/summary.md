# DROID-SLAM (arXiv 2108.10869)

Recurrent flow updates plus a dense bundle adjustment layer give camera poses and per-pixel depth. Base of MegaSaM and ViPE.

## Training on its own estimates (main.tex Sec. 3.3, Experiments; supp)

- 7-frame clips, 15 update iterations unrolled, batch 4, 250k steps, 1 week on 4 RTX 3090.
- First two poses fixed to the truth to remove gauge freedom; the other poses are the network's own, refined over the iterations, with backpropagation through the DBA layer (Sec. 3.2).
- Supp: training on flow alone and adding BA only at test is "unstable and prone to failure"; the loop must be in training.

## For us

Same pattern as DPVO: the system's own estimates come from the unrolled iterations inside one training step, short clips, gradients through the geometric layer.

Read: main.tex method, training, experiments setup; supp ablation text. Code not read.
