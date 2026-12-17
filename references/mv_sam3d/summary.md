# MV-SAM3D

Source: arXiv 2603.11633, code devinli123/MV-SAM3D

What it does

Training-free fusion of SAM 3D latents from several posed views and masks.

Details, copied from the old README

- MV-SAM3D (arXiv 2603.11633, code devinli123/MV-SAM3D): training-free; several posed views and masks in, SAM 3D latents fused, sparse voxels and Gaussians out. GSO-30 CD x1e-3: 2 views 20.2, 5 views 17.3, single-view SAM 3D 42.0. Gains stop at 3-5 views. Occlusion shown by pictures only. A100 80 GB, no timing, licence unstated.

Fit and first test: Axolotl3D and Points-to-3D take what our bodies hold (posed frames, masks, partial points); Axolotl3D also takes views, so it should be tried first, once its weights are out. Points-to-3D on a VGGT-style point set is the cheaper second. Until weights appear, MV-SAM3D (code exists) is the one to run. Test on our rule: score only the never-seen side, against the mirrored seen points. Re-run it each time more of the body is seen, since none of them updates by itself.

For our design

The one to run until the Axolotl3D weights appear.

How much was read

Body read through a page reader (5 Dec 2026).

Verbatim (TeX, 17 Dec 2026)

- Sec 3.2: "At each flow matching step, we query the velocity field with each condition independently and fuse the predictions via a weighted combination:" followed by Eq: \hat{v}(x_t, t) = \sum_{i=1}^{N} w_i \cdot v_\theta(x_t, t, c_i).
- On DTC (SAM 3D-Video 2612.12129, Table 2): F@1 70.6, CD 0.97, offline with cameras and depth.
