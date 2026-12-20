# RecGen (arXiv 2604.27106)

Read from the TeX in source/: intro, method, implementation details, tables for pose and shape, ablation, efficiency, multi-sample. Appendix only searched.

## What it does

One or two RGB-D views plus object masks in. A TRELLIS-style rectified-flow model generates the object's sparse structure and its Sim(3) pose together in the camera frame, then a second flow generates the structured latents. It completes a partly occluded object, so it is shape completion by generation with conditioning on depth.

## Facts asked for

- Representation: TRELLIS sparse structure. 64^3 occupancy grid, encoded by a 3D conv VAE to a 16^3 x 8 latent, then sparse structured latents for the surface (TRELLIS VAE). Pose is one extra token in the same denoiser.
- Network: TRELLIS-image-large initialisation, about 1.2 billion parameters. Not small.
- Conditioning: cross-attention on DINOv2 image features plus point map features and mask features. The mask is a positional signal, not a mask-out. Depth comes from the point map. Trained on FoundationStereo depth, not perfect rendered depth. CFG drop rate 0.1.
- Seen part kept exact: no. Seen geometry is only a condition. Multi-view gain is small (HB CD 0.032 to 0.029).
- Sampling: 50 denoising steps, CFG 3.0. Table efficiency, A100, 10 HB samples: 7.3 s and 14.1 GB total, against SAM 3D 13.0 s and 22.0 GB.
- Training data: 198K assets (Objaverse-XL, ABO, HSSD, PhysXNet, PartNext, PartNet-Mobility) placed in mini scenes with occluders, 20 renders each, 3.2M images with depth, stereo depth, masks, poses. 55K iterations, batch 512, 64 H100, about 48 h.
- Code and weights: not stated in the TeX.

## Numbers

Table of object and part results, 1 view, CD_norm / ADD-SB / ADD-SB@0.05:
- HB: RecGen 0.032 / 0.049 / 73.8%. SAM 3D 0.033 / 0.062 / 54.6%.
- ReOcS: RecGen 0.019 / 0.032 / 89.5%. SAM 3D 0.026 / 0.057 / 43.6%.
- LM-O: RecGen 0.050 / 0.068 / 50.0%. SAM 3D 0.057 / 0.110 / 17.6%.
- ArtVIP parts: RecGen 0.026 / 0.034 / 84.0%. SAM 3D 0.056 / 0.073 / 45.8%.

Multi-sample on HB (5 seeds): single seed CD 0.031, ADD-SB 0.048. Pointmap alignment choice 0.029 / 0.043. Oracle best of 5 0.023 / 0.037.

Ablation (full model CD 0.042 / ADD-SB 0.062 mean): no stereo depth 0.048 / 0.078. No pretraining 0.044 / 0.067.

## For the design

- Shape quality is nearly saturated by one view (CD 0.032 vs 0.029 with two), so the pose and the choice among samples matter more. Choosing the sample by alignment to the point map gains about a third of the oracle gain.
- Training on estimated (stereo) depth helps real depth, which is the same lesson as our estimated-input test.
- Too big (1.2B, 7 s) for a small completer; useful as a reference point for generative completion with depth.
