# MCC

Source: arXiv 2301.08247 (CVPR 2023). TeX in source/. Old, kept because it measures unseen shapes against the amount of training data, which no newer paper found does.

What it does

One picture plus the 3D points seen in it to the whole shape: a transformer reads both, then says for any asked 3D point whether it is inside, and its colour. Trained on CO3D-v2, about 37,000 videos of 51 kinds of thing, 10 kinds held out.

Key numbers (fig. Scaling Behavior Analysis, F1 on the held-out kinds)

| share of the training data | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| fewer things, same kinds | 51.6 | 53.2 | 53.6 | 54.8 |
| fewer kinds, all their things | 49.8 | 51.3 | 54.2 | 54.8 |

So four times the things gives 3.2 points and four times the kinds 5.0.

Turns: every training example's seen points, asked points and truth are turned together by a random angle up to 180 degrees about each axis, and the picture is left as it is; also scaled .8 to 1.2 ("Training Details"). Said to "build in rotation equivariance". There is no test without it.

Points alone, no picture: 53.9 against 56.7 (table Ablations).

For us

- More different shapes help slowly here too, and different kinds help more than more of the same.
- The turning trick costs nothing where the shape is graded on distances: turn the points and the asked places together at each step.

Read: object part of the experiments, scaling figure, ablations; the rest by grep.
