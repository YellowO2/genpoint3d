# Multiple shooting for simulator fitting

Source: Heiden et al., arXiv 2109.08815

What it does

Multiple-shooting likelihood for simulator parameters.

Details, copied from the old README

- Heiden et al., multiple shooting (arXiv 2109.08815, HTML): single-shooting likelihood is rugged; the multiple-shooting one "is significantly smoother and therefore easier to optimize". Real double pendulum, 10 windows, Table II, SVGD KL(real, sim) 8803 to 5204, MMD 0.72 to 0.04; SGLD MMD 2.12 to 0.08; NUTS and Emcee gain nothing. One real dataset.

For our design

Window-wise fitting is smoother than one long shot.

How much was read

HTML (5 Dec 2026).
