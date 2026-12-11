# VolFill

Source: arXiv 2605.31466. Weights and MIT code out (GitHub ngoductuanlhp/VolFill, Hugging Face TuanNgo/VolFill); training code listed as todo.

What it does

One image to the complete geometry of the scene, hidden parts included, as a truncated distance grid sampled by a latent diffusion transformer (12 blocks, width 768), conditioned on frozen MoGe-2 features and the visible geometry through a zero-init layer. No object masks.

Key numbers

- Conditioning ablation: DINOv2 chamfer 5.46, F 35.98; VGGT 4.32, 42.30; MoGe-2 3.81, 46.80 (Table ablation).
- Trained on 3D-FRONT and ScanNet++ on two A6000/L40S: 3 days for the VAE, 2.5 days for the transformer (training protocol).

For our design

Frozen geometry features (MoGe-2) hold more of what fills hidden surfaces than DINOv2. If a shape head on our frozen DINOv3 context stays weak, adding a frozen geometry encoder's features is the first thing to try. Static scenes only, one image.

How much was read

TeX: abstract, intro, conditioning and training paragraphs, the conditioning ablation, by search. Not read: the rest.
