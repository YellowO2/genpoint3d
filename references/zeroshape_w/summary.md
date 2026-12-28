# ZeroShape-W (2403.14539, CVPR 2025)

Source: arXiv 2403.14539v3, "Robust 3D Shape Reconstruction in Zero-Shot from a Single Image in the Wild".

One uncut photo of one main thing, with clutter and things in front of it, to its whole shape as inside or outside at any 3D point, in one pass, in the camera's view.

How: a DPT-Hybrid network says depth, the lens, a mask of the seen thing and a mask of what covers it. The seen 3D points and the cover mask go through a ResNet50, and each asked 3D point reads them by 2 cross-attention layers. So the picture's notes never reach the shape part; only depth and masks do.

Data: over 1 million pictures from Objaverse and ShapeNet shapes, repainted by an image generator, new backgrounds, occluders pasted on. 4 RTX 3090.

Numbers, real photos of Pix3D (main table): 193.7M parameters, F 38.2, Chamfer 0.097; ZeroShape with SAM 32.1, 0.116; OpenLRM with SAM 31.0, 0.121. Covered things only: F 34.2, ZeroShape 30.2; uncovered 43.6 against 34.6.

Limits, theirs: smooth shapes, trouble with things cut by the picture's edge.

Code and weights: none found on the project page or GitHub (29 Dec 2026). ZeroShape itself has code and weights out, no licence file.

For us: it shows that practising with things pasted in front helps a one-pass network on real covered things. It goes through depth and masks, which we left, and there is nothing to borrow.

Read: method, tables, supplement from TeX.
