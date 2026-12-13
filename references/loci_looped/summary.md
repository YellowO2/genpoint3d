# Loci-Looped

Source: arXiv 2310.10372 (TeX read: method, losses, results, training, hyperparameters, appendix ablations)

What it does

Per-slot Gestalt (appearance) and position codes. An outer loop feeds the pixel prediction error back to the encoder. An inner loop is a learned percept gate that blends, per object, the observed slot state and the slot state the model predicted. The gate is a rectified tanh, so it can close to exactly 0, with noise to push it to open or closed, and an L0 loss on gate openings. An occlusion state per slot (from a full-shape object mask, threshold 0.8) is an input to the gate. The transition module is GateL0rd recurrent layers plus attention across slots.

Key numbers

- Tracking, ADEPT (main table): error 2.6 +- 2.7, 96.6% successful trackings, MOTA 0.84. Loci-Visibility (no occlusion state) 7.7, 43.6%, 0.64. Loci-Unlooped (no inner loop) 12.4, 7.4%, 0.76. Loci v1 12.5, 38.4%, -1.34. G-SWM 26.8, 7.1%, 0.23. SAVi 26.7, 3.2%, -0.67.
- Gate opening penalty lambda (appendix ablation table, 300k updates): 5e-5 gives visible 3.3, occluded 2.8, 77.1% success; 5e-6 gives 5.3, 5.2, 54.5%; 5e-7 gives 11.6, 7.1, 0%. A stronger penalty slightly hurts reconstruction but is needed for tracking through occlusion.
- Reconstruction weight: 0.33 gives 96.0% success, 0.1 gives 84.5%, 0.0 gives 70.5% (same table). Reconstruction also stabilises training.
- Training: truncated BPTT over consecutive frames, three training phases, first frames teacher forced. Random blackouts of the input are used so the model learns to run on its own guess.
- Background: not a slot. A background image is given as a supervised input to the decoder, and the encoder gets a learned background mask. The paper says a background and camera module would be needed for real-world data.
- Cost: no parameter count found.

For our design

The two things that make hidden-frame tracking work here are the per-object gate that can fully close, and the occlusion state fed to it. Without the inner loop, success falls from 96.6% to 7.4%. Blackout training and the L0 pressure to rely on the guess are needed so the guess is actually used.

How much was read

Method, results, training and hyperparameters, appendix ablations. Not read: the transition module and update gate details, and the other appendix figures.
