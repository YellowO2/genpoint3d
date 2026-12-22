# Which loss makes local shape good, and what rates fine-tuning uses

Read 23 Dec 2026, TeX and configs. MoGe-1 (2410.19115) losses and ablation, SurGe (2605.31577) loss ablation, DA3 and Pi4 losses; training settings of Pi4, Pi3, VGGT, DA3, DVLT, MoGe-3, SurGe.

## Losses

MoGe-1's local loss: spheres of three sizes, each aligned with its own scale and shift. ViT-B, without it to with it (tab:ablation): local point Rel 7.47 to 7.16, scale-invariant depth 7.94 to 7.82. With the global loss only, what is predicted and how it is aligned moves local Rel more: 9.19 for log depth, 7.62 for affine-invariant points with their exact alignment.

SurGe keeps the global and the sphere losses and adds one surface loss (tab:loss):

| added | ETH3D local AbsRel | ETH3D normal error | ETH3D global AbsRel | Sintel local AbsRel | Sintel normal error |
| --- | --- | --- | --- | --- | --- |
| nothing | 2.81 | 19.8 | 3.58 | 7.97 | 27.4 |
| normals | 2.87 | 19.1 | 3.51 | 7.97 | 25.8 |
| log-depth gradient | 2.78 | 18.4 | 3.72 | 7.86 | 24.8 |
| point gradient (PGM) | 2.66 | 18.3 | 3.51 | 7.66 | 24.5 |

Sphere losses "only weakly constrain whether neighboring pixels form a locally consistent 3D surface". PGM is the 3D difference of two neighbours over the nearer one's depth, with pairs across occlusion edges left out.

DA3's main gradient loss is on plain depth, weight 1, no ablation; its teacher adds MoGe's global and local losses and normals. Pi4: local point loss plus SurGe's PGM, depth breaks left out (method.tex:118).

No paper compares the gradient alone with the spheres alone.

## Rates

| who | trunk | new or head parts | clip | warm-up, frozen |
| --- | --- | --- | --- | --- |
| Pi4, last geometry stage | 1.5e-5, encoder 2e-6 | - | not stated | geometry frozen for motion; loops 8 to 16 at random in training |
| Pi3 training code | 5e-5 | - | 1.0, batches with loss over 10 handled apart | encoder frozen |
| VGGT fine-tuning config | frozen | 5e-5 | 1.0 per part, "feel free to reduce this if you see instabilities" | first 5% |
| DA3 teacher and metric model | 5e-6 encoder | 5e-5 | - | - |
| DVLT (looped), from scratch | 3e-4 | - | - | LayerScale; second stage 1e-4 with all but the depth decoder frozen |
| MoGe-3 | 5e-6 | 1e-4 heads, 2e-4 refiner | 1.0 | trunk frozen 1,000 steps, warm-up to 2,000 |
| SurGe | 3e-5 | 3e-4 | 1.0 | the same, 1,000 and 1,000 |

Nobody reports the loop itself as unstable: Pi4's looped and unlooped models have similar early curves (design_lessons.tex). Nobody found who freezes only the norms or gates.

## For our design

These are evidence for the rate of Pi4's half and for which pixel pairs the slope loss should count.
