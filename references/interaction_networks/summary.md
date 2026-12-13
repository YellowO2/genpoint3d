# Interaction Networks (1612.00222)

What it does: objects plus pairwise relations. A relation MLP f_R computes an effect per relation, effects are summed per receiver, an object MLP f_O predicts next velocity. One message-passing step.

Read: main text and appendix.

Static scene: walls are static rectangular box objects in the same object set, with inverse mass 0 and relation attributes. No special wall feature.

History: none. Input is the current state (position, velocity, attributes, external effects). Target is the next-step velocity.

Training
- One-step MSE. Adam lr 1e-3, times 0.8 on plateau (40 epochs). Batch 100, 2000 epochs. Data 2000 scenes x 1000 steps, 1M/200k/200k train/val/test pairs.
- Noise: std 0.05 of each element's dataset std on 20% of input positions and velocities early, reduced to 0 over epochs 50-250. No clear MSE change, slightly more realistic rollouts, less drift of static objects.
- L2 regularization on the effects improved generalization and drift.
- No multi-step loss.

Cost: f_R four 150-wide hidden layers, output 50; f_O one 100-wide hidden layer. One step.

Results (Table tab:mse, const-vel / MLP / dynamics-only IN / IN): n-body 82 / 79 / 76 / 0.25; balls 0.074 / 0.072 / 0.074 / 0.0020; string 0.018 / 0.016 / 0.017 / 0.0011. Generalizes from 6 bodies to 3, 9, 12.

For our design: the earliest form of learned physics from object state; no history needed when state has velocity. Walls as objects with mass 0 is the same idea FIGNet uses for the floor.
