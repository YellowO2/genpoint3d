# OCH3R

Source: arXiv 2605.13018 (May 2026, Stanford). TeX in source/. No code found.

What it does

One RGB image in, one forward pass, per pixel: metric depth, a CLIP category embedding, object coordinates (NOCS) and two 3D Gaussians that may leave the ray. Pixels of one object, taken together in its own frame, give its whole shape and 6D pose. 48-layer VGGT-style transformer from DINOv2. Each object is supervised in its own frame from 42 renders of its mesh.

Key numbers

All heads against one head removed (tab:ablation_multi_task, PACE val), depth delta1: all 95.6, without object coordinates 88.2, without categories 91.1, without the whole-shape Gaussians 95.2. So knowing which object and which part of it helps depth most, the back shape little.
Mask grouping about 200 ms an image, plus under 10 ms an object for pose.

For our design

Depth is a head beside the object heads, not made from them. The Gaussians start from the predicted depth, so a wrong depth moves the object (Depth-Gaussian coupling, limitations): object from depth, the opposite order to what the user asked for. Other limits: mirror and glass, blurred backs.

How much was read

TeX: method, ablations, depth tables, limits by search. Not confirmed: code, network time, objects cut by the image edge. Tabletop and indoor data only.
