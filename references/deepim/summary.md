# DeepIM (2018): iterative matching, own output becomes next input

What it does: refines a pose by rendering at the current pose and predicting a relative transform.

Training (1903.tex l.374-381, 430-433): initial pose is GT with noise, N(0, 15 degrees squared) on Euler angles (rejected over 45 degrees), 1, 1 and 5 cm translation noise. Multi-iteration training: each predicted pose becomes the next training example. Text says single-step training does not improve with test-time iterations.

For our design: a per-iteration form of training on own predictions, with detached starts. Iteration count and ablation not verified.

Read: training section only.
