# Points-to-3D

Source: arXiv 2603.18782

What it does

TRELLIS fine-tuned to inpaint a latent from a voxelised visible point cloud plus an occupancy mask.

Details, copied from the old README

- Points-to-3D (arXiv 2603.18782): TRELLIS fine-tuned to inpaint a latent from a voxelised visible point cloud plus an occupancy mask; points can come from VGGT. Toys4K CD 0.013, F 0.964 vs TRELLIS 0.034, 0.832; with VGGT points CD 0.024. Real inputs (Pix3D) qualitative only. Code and licence not stated.

Fit and first test: Axolotl3D and Points-to-3D take what our bodies hold (posed frames, masks, partial points); Axolotl3D also takes views, so it should be tried first, once its weights are out. Points-to-3D on a VGGT-style point set is the cheaper second. Until weights appear, MV-SAM3D (code exists) is the one to run. Test on our rule: score only the never-seen side, against the mirrored seen points. Re-run it each time more of the body is seen, since none of them updates by itself.

For our design

Cheaper second try on a VGGT-style point set.

How much was read

Body read through a page reader (5 Dec 2026).
