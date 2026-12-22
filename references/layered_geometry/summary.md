# World Tracing

Source: arXiv 2606.13652 (NeurIPS 2026 spotlight), World Labs and UIUC. Inference code and weights out (GitHub haoz19/world-tracing, Hugging Face haoz19), CC BY-NC-ND 4.0, no training code (checked 12 Dec 2026).

What it does

The layered rays of LaRI, made generative: for every pixel an ordered stack of 6 camera-space points (the seen surface, then the hidden crossings), sampled by a diffusion transformer over the pixel grid (flow matching, 20 steps). Three models of one family: objects, scenes, dynamic objects (the object model plus temporal attention, 24-frame clips, long videos by overlapping windows).

Key numbers

- 1.7B parameters (1.4B trainable), a frozen MoGe ViT-L encoder; trained on 64 H100, 100K + 100K steps, the dynamic model 50K more (Sec. implementation, App. training).
- Data: about 300K objects (17M views), 3D-FRONT and an internal scene set, 16.8K animated assets (Sec. data).
- Temporal blocks start with a residual scale of 1e-5, so the video model equals the image model at the start (App. architecture).

What each model needs

- Scene model: the whole frame, no object masks (only sky masked); trained on indoor renders.
- Dynamic (video) model: RGBA frames, the alpha being the object's mask (README).

Quotes

- "replacing regression with flow-based diffusion models to represent multi-modal distributions of occluded surfaces" (related work)
- LaRI's "mask prediction often collapses after the first few layers" (Sec. representation)

For our design

Confirms layered rays as the form for whole scenes with no cut-outs, and that it extends to video by adding temporal attention. Not a backbone we can start from: inference only, no-derivatives licence, 1.7B, and its video model still needs a mask per object. Usable at most as a teacher at training time, licence permitting. Its warning for a regressed head: where the back is ambiguous, regression averages.

Seen side

World Tracing's first layer against depth models, AbsRel. 3D-FRONT held out: 0.0114, Pi3X 0.0260, MoGe-2 0.0269, LaRI 0.0359 (tab:scene_geometry; it trained on 3D-FRONT). Real photos (tab:real_scene_depth, best of 8 seeds): NYU 0.0382, Pi3X 0.0341, MoGe-2 0.0388; ETH3D outdoor 0.0495, Pi3X 0.0434, MoGe-2 0.0501. So level with depth models on real scenes, not ahead. The real-photo rows also trained on real depth.

How much was read

TeX: abstract, intro, representation, architecture and implementation paragraphs, data, related work, parts of the appendix by search; the repo README. Not read: result tables in full, applications.
