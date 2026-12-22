# Flow4RT

Source: arXiv 2611.40995.

What it does

One dense head gives paired point maps for two views and a rigidity weight per pixel. Motion is a closed-form weighted Procrustes fit, trained through the fit; no pose head. Weights limited to an object's mask give that object's motion without running the network again.

Training: 14 datasets (Kubric 5,000 samples per epoch), 100 epochs, 8 H100, lr 5e-5, gradient clip 10.

For our design

A way to get object motion from points and a mask rather than from a pose head. No ablation of fit against direct regression was seen; MoSE3 has one.

How much was read: TeX method and data table (22 Dec 2026). Code not checked.
