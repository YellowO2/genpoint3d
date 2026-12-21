# SEVA, Stable Virtual Camera (arXiv 2503.14489, ICCV 2025, Stability AI)

Any number of posed input images and any target cameras in, the target views out. A multi-view diffusion UNet from SD 2.1 with attention across all views; the cameras given per pixel as Plücker rays.

## Numbers
- One image, large-viewpoint set NVS, SV3D split (tab/exp_set-nvs.tex, tab:setnvs_large): GSO PSNR 20.65 vs SV3D 20.38; OmniObject3D 19.25 vs SV3D 19.28. The paper calls them similar at one input.
- Its wins are with 3 or more inputs and on scenes (same table, small-viewpoint table).
- OrbitNVS (2603.19613) reran it, one image, level orbit: GSO 18.3 vs EscherNet 20.8, SV3D 18.9; 13.7 at 60 degrees of elevation swing (from the agent, not checked by me).

## How
- SD 2.1 latent UNet, 2D self-attention made 3D across views, a 1D view-axis attention added: 1.3B, all trained (sec/3_method.tex).
- Input latents, Plücker map and an input-or-target flag concatenated as channels; the camera also by adaptive layer norm; a CLIP image vector added.
- M in, N out in a window T (8, then 21); M drawn from 1 to T-1 in training; 100K steps at batch 1472, then 600K at 512.
- Cameras made relative to the first input and scaled into a [-2,2] cube. With one image this gives a scale ambiguity: "we sweep the unit length for camera normalization from 0.1 to 2.0" and pick the best per scene (sec/4_experiments.tex).
- Weights gated on HF, non-commercial.

## For us
2D stand-in for seeing an object from the other side. Generative: it makes up the hidden side, where LVSM cannot. The camera enters per pixel, not as one vector. No 3D inside; one image needs a scale guess, which we have from depth.

## Read
sec/3_method.tex, sec/4_experiments.tex, tab/exp_set-nvs.tex, tab/exp_set-nvs_app.tex, tab/benchmark_nvs.tex (by a sonnet agent; the one-image table checked by me).
