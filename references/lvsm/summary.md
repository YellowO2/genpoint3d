# LVSM, Large View Synthesis Model (arXiv 2410.17242, ICLR 2025 oral, Adobe and Cornell)

Posed images and a target camera in, the new view out, in one pass of a plain transformer. No 3D inside, no noise, no sampling.

## Numbers
- Object level, 4 input views (tables/main_comparison.tex): GSO 256 px PSNR 31.71 vs GS-LRM 29.59; 512 px 32.36 vs 30.52; ABO 256 px 32.47 vs 28.98.
- Scene level, RE10K 2 views: 29.67 (also listed in SEVA's table).
- One image: "also works with a single input view for many cases" (sec 4, Single Input Image), only a figure of PSNR against the number of views, no table.

## How
- Images and their Plücker rays (6 channels) patchified at 8 by 8, joined per patch, a linear layer to tokens; the target view's rays tokenised the same way.
- Decoder-only: 24 layers, width 768, full self-attention over source and target tokens; a linear layer and sigmoid on the target tokens give the RGB patches. Encoder-decoder with 3072 latent tokens is faster, 1 to 3 dB worse.
- From scratch, MSE plus perceptual loss. Objects: Objaverse 730K, 4 in and 8 out, 64 A100, 7 days at 256 px plus 2.5 days at 512 px.
- Code is a re-implementation (haian-jin/LVSM) with scene weights only; no object weights listed.

## Limits
- "they can't hallucinate unseen regions" (5_appendix.tex, limitations): noisy, flickering patterns where nothing was seen.

## For us
The 2D picture of plain regression: excellent where the inputs cover the target, poor on the never-seen side. Needed a very large from-scratch budget.

## Read
sections/3_method.tex, 4_exp.tex, 5_appendix.tex, tables/main_comparison.tex (agent; the object table and the limitation checked by me).
