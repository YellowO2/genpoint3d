# HO4RT (arXiv 2612.32264, 22 Dec 2026)

Egocentric RGB video to 3D point tracks of hands and objects. Frozen Depth Anything 3, a Point4D-style decoder that asks for a 3D point at any time. Each query is told which entity it is on (hand, object, background, from SAM 3 masks). Then two corrections: one from what the target frame shows at the predicted place, one from the motion of nearby points on the same entity.

Key numbers (48 frames, median scale per clip, EPE-Inv is mm on hidden points)

- Rigid objects (HOI4D, TACO), Table tab:ho4rt_component_ablation: fine-tuned Point4D EPE-Inv 44.2, plus entity label 42.4, plus the look at the target frame 40.9, plus neighbours' motion 39.1. APD-M 55.4, 57.9, 59.1, 60.6.
- Clips never trained on (supplement tab:supp_cross_domain_ablation), ADT: EPE-Inv 141.3, 137.0, 129.3, 129.3; so there the neighbours' motion adds nothing for hidden points, the look at the target frame gives the larger part.
- Own hand-object subset of ADT, EPE-Inv: HO4RT 129.3, Point4D 215.3, SM4RT 228.4, SpaTrackerV2 280.3. Not our 12 clips, so not comparable to our scores.

How the motion step works (method, supplement): support points on the same entity, up to four local SE(3) moves by robust Kabsch per query, mixed with weights fixed over time, added as a bounded correction through a learned gate. The candidate position gets its own loss before the gate, "since small gating values may attenuate gradients" (Training Objectives).

For us

- The same shape as ours: a frozen brain, then object identity, then a position. Its look at the target frame is the part that carries over to new data: put the predicted place back into the frame, read notes, depth and mask there, and output a correction.
- Its loss on the correction before the gate is worth copying wherever we gate.
- It is given masks and has no whole shape, object list or physics.

How much was read: method, experiments, the supplement's tables. Only a project page repo on 25 Dec (HO4RT/ho4rt.github.io).
