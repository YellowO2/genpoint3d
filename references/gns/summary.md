# GNS: Learning to Simulate Complex Physics with Graph Networks (2002.09405)

What it does: particles are nodes, edges connect particles within a radius, an encode-process-decode graph net predicts each particle's acceleration, Euler integration gives the next position. Trained on one step, rolled out for thousands.

Read: main.tex and supplement fully; the code (deepmind-research/learning_to_simulate, learned_simulator.py, train.py) for defaults. Ablation numbers are in figure PDFs only, so values below are read from bar heights and are approximate.

Static scene
- Flat axis-aligned walls are not particles. Feature is the clipped distance to each wall: (pos - lower, upper - pos) / R, clipped to [-1, 1] (code: normalized_clipped_distance_to_boundaries). Supp. Implementation Details.
- Irregular obstacles (ramps) are boundary particles, normal nodes with a learned material-type embedding (size 16), masked out of the loss.

History and features
- C = 5 previous velocities (6 positions; INPUT_SEQUENCE_LENGTH=6). Node: position (not used in the relative encoder), C velocities, material embedding, wall distances. Edge: relative displacement and its norm.
- Ablation on C (Goop, supp. other_ablations, approximate): rollout MSE C=1 8e-3, C=2 3e-3, C=3 4e-3, C=4 and 5 2.1e-3. One-step MSE about 3e-9 for C>=2. Text: big gain from 1 to 2, similar after.

Training
- One-step L2 on normalized acceleration. Adam, batch 2, up to 20M steps, lr 1e-4 to 1e-6 exponential.
- Random-walk noise on the input velocity stack, sigma_v 3e-4 (paper; code default 6.7e-4), positions follow from the noisy velocities, target acceleration corrected for the noise in the last velocity.
- Noise std ablation (Goop rollout MSE, approx): 0: 1.2e-2, 3e-5: 6.5e-3, 1e-4: 5e-3, 3e-4: 2.2e-3, 1e-3: 2.5e-3, 3e-3: 6e-3. One-step MSE rises with noise (1.4e-9 to 3e-8).
- Noise type: random walk 2.2e-3, uncorrelated 4e-3, only last 5e-3, correlated 8e-3. Correcting position noise instead of velocity noise is much worse (1e-2).
- No pushforward, no multi-step training. Paper says noise is cheaper and generalizes better than short rollouts.

Cost
- Latent 128, MLPs 2x128 with LayerNorm, 10 message-passing steps, unshared. Parameter count not stated. Radius gives 10-20 neighbors.
- Ablation (Goop rollout MSE, approx): 0 steps 4e-2, 10 steps 2.2e-3, 15 steps 1.5e-3; shared weights 5e-3; radius 0.003: 5e-2, 0.015: 2.2e-3, 0.03: 8e-4; absolute vs relative encoder 1.3e-2 vs 2.2e-3; latent 16 bad, 128+ good.
- Inference: Water-3D 7.8k particles 110k edges 0.358 s/step; Goop 1k particles 0.030 s; BoxBath 1k particles 0.0475 s. Mostly neighbor search.
- BoxBath (rigid box in water): one-step 54.5e-9, rollout 4.2e-3; the box stays rigid even with C=1.

Quotes: "random walk" noise best; noise "more efficient" than rollout training.

For our design: noise on the input history with target correction is the standard way to make a one-step model survive rollouts; C=2 is the minimum with a clear gain; walls as clipped distance features is cheap but only works for fixed flat boxes.
