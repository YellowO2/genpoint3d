# COM4D

Source: arXiv 2512.05272 (v2 Mar 2026, CVPR 2026), INSAIT. Code insait-institute/COM4D, weights on Hugging Face INSAIT-Institute/COM4D (README TODO list is unclear on what is complete).

What it does

Monocular video (fixed camera) to a scene of several objects: static objects once, each dynamic object as one shape latent per frame. One DiT built on TripoSG (a point-set VAE prior, SDF decoder), trained on static multi-object scenes (3D-FRONT) and single deforming objects (DeformingThings) by alternating spatial and temporal attention blocks, mixed at test time.

For our design

The opposite choice to 4DAnything: a shape per frame for moving things, so no point identity between frames. Shows a point-set shape prior (TripoSG) working inside a multi-object, multi-frame model. No camera motion, no physics, no forecast.

How much was read

TeX: method section start (preliminaries, attention parsing). Not read: experiments, appendix.
