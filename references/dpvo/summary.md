# DPVO (arXiv 2208.04726)

Deep patch visual odometry: sparse patches, a recurrent update operator proposes flow revisions and weights, two Gauss-Newton steps in a differentiable bundle adjustment give poses and patch depths.

## Training on its own estimates (main.tex, Training Details)

- "We train on sequences of length 15." The first 8 frames initialise, "the next 7 frames are added one at a time", 18 update iterations unrolled.
- "For the first 1000 training steps, we fix poses with the ground truth", then the network estimates poses itself.
- At test a new pose starts from a constant velocity model on its own past poses (Expansion).
- So own estimates are made inside the training step, sequentially as frames are added, with gradients through the BA layer ("backpropagate gradients through the Gauss-Newton iterations"). No separate no_grad pass.
- Loss 10 L_pose + 0.1 L_flow; 240k steps, batch 1, one RTX 3090, 3.5 days.

## For us

The VO standard trains from its own pose estimates in the training step itself, short clips (15 frames), after a short warm start with true poses. No noise around the truth.

Read: main.tex method and training sections; appendix on BA. Code not read.
