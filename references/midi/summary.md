# MIDI-3D

Source: VAST-AI and Tsinghua, CVPR 2025, arXiv 2412.03558. TeX in source/, code in repo/. Weights HF VAST-AI/MIDI-3D, repo Apache-2.0, 3D-Front data CC-BY-NC-4.0. No training code (training_step is a stub).

What it does

One image to several whole objects, placed in one scene, by one network. Each object's input is the whole frame with the other pixels set to white, its mask and the scene RGB, stacked as 7 channels at 512 (Sec. 4.1). No depth. Masks from Grounded-SAM at inference.

Architecture (Sec. 4, 5.1, Suppl., code)

- Encoder: DINOv2 ViT-L/14, first layer widened to 7 channels, fine-tuned; plus CLIP ViT-L/14 on the object image (1 token). Both reach the generator by cross-attention.
- Generator: VAST's image-to-3D rectified-flow DiT (TripoSG style), 21 blocks, width 2048; per object a latent of 2048 tokens x 64 (VecSet, frozen VAE, SDF decoder).
- Objects see each other: 5 of the 21 self-attention layers (blocks 8 to 12) let each object's tokens attend to every object's tokens, the same weights (Sec. 4.2). One shared noise level. Up to 7 objects.
- Placement is implicit: every object is generated directly in the scene's normalised frame [-1, 1], so there is no pose, scale or position output (Suppl. Limitations). Small objects get few cells; they name canonical space plus a pose as future work.
- Output: one SDF mesh per object, no colour; floor and walls not generated. Texture is a separate MV-Adapter step (about 30 GB).
- Loss: rectified flow only (Sec. 4.3). Data: about 15,000 cleaned 3D-Front rooms, 11 views each, last 1000 rooms are the test set; 30% of steps are single-object Objaverse with the object attention off. 5 epochs on 8 A100s; 15 GB at 1 object to 21 GB at 7 (Suppl. tab:training_cost); 40 s a scene on an A100.

Numbers (tab:comp_metrics, CD-S / F-S / CD-O / F-O / IoU-B)

- 3D-Front: MIDI 0.080 / 50.19 / 0.103 / 53.58 / 0.518; Gen3DSR 0.123 / 40.07 / 0.157 / 38.11 / 0.363; REPARO 0.129 / 41.68 / 0.160 / 40.85 / 0.339; DiffCAD 0.117 / 43.58 / 0.190 / 37.45 / 0.392.
- BlendSwap: MIDI 0.077 / 78.21 / 0.090 / 62.94 / 0.663; Gen3DSR 0.107 / 60.17 / 0.148 / 40.76 / 0.449.
- Ablation (tab:ablation): no object attention 0.145 scene CD, 5 layers 0.080, all 21 layers 0.127 ("overfitting and distorted object geometries"); dropping the scene image 0.134, dropping the single-object mix 0.137.

For our design

The plain case of one network giving many whole objects: a single-object generator whose middle self-attention layers are widened to all objects, nothing else new. Its weakness is ours to avoid: shapes in the scene frame, not each object's own frame plus a pose.

How much was read

TeX main and supplement, repo code and HF configs (18 Dec 2026, by an agent).
