# Gen-points (Generative Point Tracking and Forecasting)

Source: Lu, Cao, Feng, Owens, CVPR 2026, code Charles-Lu/Generative-Point-Tracking-and-Forecasting

What it does

Tracking and forecasting as one generative task, in 2D pixels.

Details, copied from the old README

- Gen-points, Generative Point Tracking and Forecasting (Lu, Cao, Feng, Owens, CVPR 2026): tracking and forecasting as one generative task, in 2D pixels. Code still empty when checked (Charles-Lu/Generative-Point-Tracking-and-Forecasting). Text in `gen_points/source/paper.txt`.

Key numbers

- Table 6, synthetic occlusion (a black square of 25% of the image at the centre), tracking-only against unified (tracking plus forecasting) training, delta_avg seen / hidden: trained on Kubric and tested on Kubric 89.9 / 48.0 to 89.1 / 50.5; Physics101 88.5 / 68.8 to 88.3 / 82.2; DriveTrack 86.8 / 42.6 to 88.7 / 56.9. Trained on Kubric forecasting and tested on DAVIS (motion out of domain): 75.6 / 61.2 to 73.8 / 60.7.
- Unified training is slightly lower on plain tracking, which they put down to model size (Sec. 4).

Quotes

- "unified model achieves significant performance gain under occlusion" (Sec. 4)
- "an out-of-domain motion prior leads to performance degradation" (Sec. 4)

For our design

The direct evidence for the user's idea that being good at forecasting makes tracking better: training the same network to forecast raised hidden tracking by up to 14 points when the motion in training matches the test, and cost under 1 point on seen points. A motion prior from other data cost a little. So our physics part should learn from motion like the test's (Kubric's own PyBullet paths as well as MuJoCo clips). 2D only.

How much was read

Text in gen_points/source/paper.txt: contributions, Sec. 4 and Table 6 read (9 Dec 2026). Code still empty when checked.
