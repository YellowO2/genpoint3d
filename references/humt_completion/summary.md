# Humt et al., generative shape completion from one depth image (DLR, 3DV 2026)

Source: arXiv 2511.11074. Code GitHub DLR-RM/shape-completion (MIT, training code out); weights not found.

What it does

3DShape2VecSet-style pipeline made smaller: VAE over a 2048-point FPS latent set, occupancy decoded by cross-attention to query points. A latent diffusion model (or an autoregressive model on a VQ-VAE) generates the latent, conditioned on the partial depth view through a pre-trained discriminative encoder (same architecture as the VAE) and cross-attention (Transformer decoder blocks). Compares diffusion against autoregression against a discriminative (one-shot) net.

Facts for the question

- Representation: vecset latent, occupancy output, mesh by Marching Cubes.
- Parameters: VAE about 35M (down from about 106M in 3DShape2VecSet, same quality, Tab model_size); latent generative models 109 to 164M ("Small" one-third size variants exist and are clearly worse: FID 39.5 vs 32.6).
- Conditioning: cross-attention on features of the partial point cloud (from depth); prepending the vector is the alternative (Tab cond_type). The seen part is not kept exact.
- Steps: 18 diffusion steps (Karras-style); T=35 improves FID 34.1 to 31.6, T=100 gives 30.9 (Tab diff_steps). No wall-clock time reported.
- Training: ShapeNet v1 only, partial views rendered as depth, Kinect-like noise task; VAE 800 epochs on 4 A100-80GB under 1 day, generator 2000 epochs under 2 days.
- Not Objaverse; evaluated on 5 ShapeNet classes for Kinect task.

Key numbers

| Table | Row | Result |
|---|---|---|
| recon_quality | VAE watertight | CD 0.0318, F1 98.3 |
| recon_quality | VAE original meshes | CD 0.0911, F1 77.2 |
| depth_cond_test (object coordinates) | discriminative / generative | CD 0.1178 / 0.1217, F1 70.7 / 69.1 |
| depth_cond_cam_test (camera coordinates) | discriminative / generative | CD 0.1251 / 0.1280, F1 69.1 / 68.1 |
| test_kinect, best of 10 samples (by F1) | all-class 1-NNA D / G | 53.6 / 48.5; FPD 203.9 / 103.4 |
| ycb_cond_test | prior Kinect net / D / G | F1 43.4 / 46.0 / 52.9 (CD 0.305 / 0.297 / 0.346) |

Quote (Sec 4): "discriminative models are forced to predict the best average result when faced with ambiguous inputs".

For our design

The single-sample generative result is no better than a one-shot net on CD and F1; the gain shows only with 10 samples and picking by ground truth F1 (an oracle), or on set-level metrics. A useful warning: for ambiguous hidden sides, a deterministic net is the mean, a generative one gives a plausible shape. Vecset diffusion at 18 steps is the standard small recipe; the 109M generator is not small. No Objaverse-scale evidence.

How much was read

Method, experiments, supplementary training section, tables (kinect table partly). Code not opened.
