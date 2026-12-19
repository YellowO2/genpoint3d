# PhyState

Source: arXiv 2612.28870 (17 Dec 2026), Stability AI and UIUC. Code yuqunw/PhyState (inference, Kubric and DROID eval, real-video demo; no training script seen), weights HF yuqun/PhyState; Stability AI Community Licence, RGB decoder CC BY-NC 4.0.

What it does

A latent world model that forecasts 3D point tracks, velocities and collisions from RGB. A pretrained encoder (DINOv3 best, also V-JEPA 2.1, OpenD4RT, Wan2.2 VAE) gives a 16x16 grid per frame, squeezed to 32 channels (PCA-initialised bottleneck, after MIRA). A D4RT-style query decoder (10 layers from OpenD4RT) answers (u, v, t_src, t_tgt, t_cam) with 3D position, 2D position, visibility, plus a velocity head and a collision head. A flow-matching dynamics model rolls the latents forward from 4 context frames; the same decoder reads observed and forecast frames.

Key numbers

- Kubric (own 31k MOVi-F-like clips, 24 frames, 256 px, first 4 seen), rollout on moving objects (tab:kubric_compare): PhyState APD 47.2, rigidity 58.4, merged objects 1.64%; video-latent baseline (Wan2.2 VAE) 43.5, 45.3, 2.96; Cosmos-Edge 4B 53.7, 58.2, 2.19.
- Fine-tuning loss (tab:supervision_ablation): frozen DINOv3 APD 39.8; 4D loss 47.2; adding an RGB loss 47.3 but worse rollout FID; RGB plus feature loss 40.6 and rigidity drops to 48.8.
- PointWorld-DROID, 10 frames ahead, cm (tab:pointworld): PhyState from one RGB frame 1.30 all, 1.91 moving; PointWorld-L from RGB-D 1.30, 1.71.

Quotes

- "good perception does not imply good forecasting" (abstract)
- "4D supervision, not RGB reconstruction, makes a better latent" (abstract)

For our design

- The forecasting half of our goal from RGB in one model, on Kubric, scored with APD on moving points: a direct forecasting reference once we turn on forecasting mode.
- Points only: no bodies, no shape, no pose; rigidity is a score, not built in (58% rigid in rollouts). Our rigid bodies and shapes are what it lacks.
- A frame encoder whose patch features stay the same over time forecasts better (their patch-consistency plot); worth knowing if we forecast in a latent.

Read: method, experiments section, tables kubric_compare, pointworld, supervision ablation; README of the repo. Not read: supplement, encoder tables in full, rope MPC.
