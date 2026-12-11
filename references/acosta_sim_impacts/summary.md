# Validating Robotics Simulators on Real-World Impacts

Source: arXiv 2110.00541, Acosta, Yang, Posa, IEEE RA-L 2022. Data: the ContactNets cube tosses (github.com/DAIRLab/contact-nets, data/tosses_processed) and Cassie jumps.

What it does

Replays real recordings in Drake, MuJoCo and Bullet from the real start state, after fitting each engine's contact stiffness, damping and friction to the data, and measures how far each drifts.

Key numbers

- Cube: 550 tosses of a 10 cm acrylic cube onto a wooden table, AprilTag poses at 148 Hz; mass 0.37 kg, friction 0.18, restitution 0.125 measured (Table cube physics).
- Mean error over a toss, best fitted parameters: position Drake 13.5 +- 8.2, MuJoCo 25.1 +- 10.8, Bullet 14.9 +- 8.9 percent of cube width; rotation 16.5, 21.7, 16.5 deg (Table cube errors).
- Fitted friction (0.10 to 0.36) is far from the measured 0.18, yet error is sensitive to it (discussion).

Quotes

- "simulators capture inelastic impacts well while failing to capture elastic impacts" (abstract)
- "occasionally caused the simulated cube to slide rather than bounce and settle on a different face" (discussion)

For our design

Even one simple cube with fitted contact parameters, replayed from its true start, ends 1.3 to 2.5 cm off on average in each engine, and some tosses land on another face. Real impacts are not reproduced exactly by any engine; the fitted parameters are not the physical ones. A learned correction trained on real motion is what the related work uses to close the gap (ContactNets on the same data).

How much was read

TeX: setup, results, discussion, the error definition. Not read: introduction, Cassie details.
