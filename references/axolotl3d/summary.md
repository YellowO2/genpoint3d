# Axolotl3D

Source: arXiv 2607.20660, NVIDIA

What it does

Hunyuan3D 2.1 fine-tuned for a mesh out of posed images, masks and a partial point cloud.

Details, copied from the old README

- Axolotl3D (arXiv 2607.20660, NVIDIA): fine-tunes Hunyuan3D 2.1; up to 6 posed images, per-view visibility masks, cameras and a partial point cloud in, a mesh out. Table on Toys4K, single view: F-score 0.922, CD 0.216 vs ShapeR 0.792, 0.398; six views F 0.977, ShapeR vIoU slightly higher. Real MVImgNet only as pictures. Normalised cube, so no metric scale. Trained on 8 A100; no cost, code or licence stated. Closest to our bodies' inputs.

Fit and first test: Axolotl3D and Points-to-3D take what our bodies hold (posed frames, masks, partial points); Axolotl3D also takes views, so it should be tried first, once its weights are out. Points-to-3D on a VGGT-style point set is the cheaper second. Until weights appear, MV-SAM3D (code exists) is the one to run. Test on our rule: score only the never-seen side, against the mirrored seen points. Re-run it each time more of the body is seen, since none of them updates by itself.

For our design

Closest to our bodies' inputs; try first once its weights are out.

How much was read

Body read through a page reader (5 Dec 2026), 100k of 150k characters.
