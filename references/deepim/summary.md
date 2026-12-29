# DeepIM (2018): iterative matching, own output becomes next input

What it does: refines a pose by rendering at the current pose and predicting a relative transform.

Training (1903.tex l.374-381, 430-433): initial pose is GT with noise, N(0, 15 degrees squared) on Euler angles (rejected over 45 degrees), 1, 1 and 5 cm translation noise. Multi-iteration training: each predicted pose becomes the next training example. Text says single-step training does not improve with test-time iterations.

For our design: a per-iteration form of training on own predictions, with detached starts. Four rounds are used in training and test.

Ablation (Table ablation_iter_size, LINEMOD, 5 cm 5 degrees; first guess 19.4; same number of updates):

| trained for | test 1 | test 2 | test 4 |
|---|---|---|---|
| 1 round | 57.4 | 58.8 | 54.6 |
| 2 rounds | 76.3 | 86.2 | 86.7 |
| 4 rounds | 70.2 | 83.7 | 85.2 |

Read: training section and the ablation on rounds.
