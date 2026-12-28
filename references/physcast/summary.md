# PHYSCAST

Source: arXiv 2612.41311 (24 Dec 2026). TeX in source/. Page physicalvision.github.io/physcast; code not checked.

What it does

A learned simulator of rigid bodies. In: the true start state of every body (surface points, place, velocity, turn, friction, bounce). Out: every body's rigid move at all asked times at once, by a small transformer (width 256, 6 layers) over body and time tokens. It never feeds its own steps back.

Key numbers (place mm / turn degrees, mean over 100 frames, 2 s)

| | MOVi-A | MOVi-B | MOVi-C |
|---|---|---|---|
| RigidFormer | 114 / 16.2 | 109 / 14.9 | 143 / 17.9 |
| PHYSCAST | 10.6 / 1.44 | 14.9 / 2.95 | 33.5 / 7.17 |

What makes the difference (MOVi-A, ablation table): all times at once and a move per body 10.6 / 1.44; all times at once but surface points, body fitted after 22.4 / 3.47; step by step with a move per body 113 / 10.2; both old ways 142 / 13.8. The rigid fit put inside training helps the points way by only 7.2% and 2.1%.

Data (sec. Data Scaling Behavior): at 1,000 simulations it is no better than RigidFormer; from 1,000 to 1 million its MOVi-C place error goes from about 14 cm to 3.4 cm.

Limits: made-up data only, true start state, no longer than the 2 s it was trained on.

For us

- Speaks for saying a place and turn per shape directly, for all frames at once, rather than points with a fit after.
- Forecasting later: a possible fast replacement for the engine, but it needs shapes, places and speeds we do not have true. MuJoCo needs no training, so nothing to do now.

Read: abstract, method, experiments, tables, conclusion; appendix by grep.
