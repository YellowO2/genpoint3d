# 4DAnything

Source: arXiv 2612.02443 (Dec 2026), CMU. Inference code github.com/nathalie000/4DAnything (MIT, pushed 2 Dec 2026); weights huggingface.co/ncc2/4DAnything (ss.pt, slat.pt, decoder.pt; SAM Licence; needs gated SAM 3D Objects). At least 24 GB for 32 frames, about 48 GB for 50. No training code seen in the README (checked 10 Dec 2026).

What it does

Feed-forward video to a complete 4D object: one canonical shape (SAM 3D's 64^3 occupancy grid in the object's own frame, then Gaussians) plus, per frame, a rotation, translation and scale and a deformation by 1000 control nodes. SAM 3D's single-image prior is adapted to video by making some of its self-attention layers attend across frames, with shared noise across frames.

Key numbers

- Syn4D, 4D Chamfer: 4DAnything 0.184, SAM 3D per frame 0.213, Motion 3-to-4 0.199, Lift4D (per-video optimisation, about 30 min) 0.935; about 2.7 min a video (Table res_combined).
- Ablation: replacing the learned canonical shape (inferred to explain every frame) by one frame's decoded shape harms reconstruction and tracking (Sec. ablations).

- Training (Sec. 4.1, Table training_data): 97,806 sequences, 82% real videos (SA-V, YouTube-VOS, MOSE) labelled offline by a slow per-video fit (Lift4D) and filtered by an LLM verifier, the rest synthetic (Syn4D, Motion 3-to-4); 8 frames a sequence; each of the two DiTs fine-tuned 1,000 steps on synthetic then 3,000 on the mix, batch 64, on 64 H100s. A short fine-tune: the 3D knowledge comes from SAM 3D's pretraining.
- Labels split motion from shape by a "rigid core": the largest group of points whose distances stay the same over the clip, aligned to frame 0 by a rigid fit (appendix, Motion Decoupling).
- Input per frame: the image, the object's mask and a point map; masks from SAM 2 style tracks.

Quotes

- "decoding each latent separately yields an independent set of Gaussians per frame without explicit correspondence" (Sec. 3.2)
- "allowing visual observations in one frame to inform occluded regions in others" (Sec. 3.1)

For our design

The strongest 2026 case for shape once, in the body's own frame, plus motion per frame, instead of a shape per frame: per-frame shapes have no correspondence, so no point tracks. It also shows a pretrained shape prior living inside a video model: the prior's own layers, made to attend across frames, fine-tuned end to end. One object at a time, masks given, no physics.

How much was read

TeX: abstract, method, experiments (setup, main table, ablation text), appendix (model and training, training data, evaluation). Not read: the extra results tables.
