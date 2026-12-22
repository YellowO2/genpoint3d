# SM4RT

Source: arXiv 2607.22534 (Tsinghua IVG, Aug 2026). Not 2611.08436, a different paper with the same name.

What it does

Monocular RGB video (12 to 24 frames) in one forward pass to depth, camera, and N learned motion tokens, each decoded to a twist sequence in se(3) over all frames (one rigid motion per base per frame). A DPT head gives each source-frame pixel sparsemax weights over the N bases, shared over time. Points move by the weighted twist, so tracking is read off the bases.

Key numbers

- TAPVid-3D minival, AJ / APD (tab:tapvid3d): ADT 32.5 / 40.6, DriveTrack 24.3 / 30.1, PStudio 16.7 / 23.6. 4RC 30.2 / 38.5 on ADT; SpatialTrackerV2 18.1 / 28.2.
- Kubric-Rigid-Eval, 147 clips of 24 frames: AJ 84.4, APD 90.6; 4RC 89.6 APD (as reported by the rival-scene-flow search; table not re-read).
- 1.38B parameters (0.17B for motion), 2.86 s and 15.7 GB per sample (tab:inference_efficiency). 5 days on 8 RTX 5880.

How it is trained

- Stage I on Kubric MOVi-F only, 100 epochs, "necessary for learning base assignments" (experiments).
- Stage II adds Stereo4D, PointOdyssey, DynamicReplica.
- Losses: depth, camera, scale; point displacement from the source frame (foreground and background split on Kubric); entropy on the assignments and a pseudo-background term (method, Training). No object labels, no matching: bases are found, not matched to true objects.
- Optional HDBSCAN on the weights then averaging the base per cluster ("SM4RT (Adaptive)").

Limits for us

- Takes RGB only; depth and camera are its own (DA3 backbone), not given.
- Assignment lives on the source frame only, so an object that enters later has no pixel and no base.
- No "is this an object" flag; N fixed, "the number of motion bases N is fixed at inference time" (appendix, Limitations).
- Soft weights blend twists, so a point can follow a mix, not one body.

For our design

The closest published model to design B: N learned queries, each a rigid motion per frame over the clip, plus point-to-query weights, trained on Kubric, scored on TAPVid-3D. What to copy: motion tokens that cross-attend to frame features and an MLP to a twist per frame; sparsemax membership; the entropy and pseudo-background losses. What it lacks: given depth, late entry, objectness, supervision by true objects.

Code and weights: github.com/wzzheng/SM4RT, with train.py, inference.py, DATA_PREPARATION.md; checkpoint on Hugging Face shjlin/sm4rt; CC BY-NC 4.0.

How much was read

TeX: method (architecture and losses), TAPVid-3D table, appendix limitations, training setup (13 Dec 2026). Repo file list, README and LICENSE. Other tables through a Sonnet search agent.

Training code (22 Dec 2026: train.py, config/train.yaml, dust3r/datasets/kubric_motion.py)

- Stage 1 trains only the motion encoder and heads (4 layers, four DA3 token levels fed in); the DA3 backbone, heads and camera decoder are frozen.
- Kubric MOVi-F, up to 6,000 clips, 24 frames in order, 518x518, colour jitter 0.5/0.5/0.5/0.1; 8,000 samples x 100 epochs, batch 1 per GPU, lr 1e-4, weight decay 0.05; scenes scaled to unit mean distance.
- Motion is regressed directly: 10 motion tokens, each a twist per frame, mixed per pixel by sparsemax; losses on moved points and a separate translation loss, background weighted down.
- So frozen backbone and direct regression do work, with about 20 times our 280 clips.
