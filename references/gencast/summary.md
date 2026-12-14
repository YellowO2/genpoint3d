# GenCast (2312.15796), one remark only

Read the training paragraph (body.tex) and supplementary comparison with GraphCast.
GenCast is trained only on single-step targets and never sees its own predictions; yet it rolls out 30 steps for 15-day forecasts (diffusion noise per step). GraphCast, by contrast, "is fine-tuned by back-propagating gradients through 12 step trajectories".
For us: evidence that a stochastic or diffusion-style step can be rolled out without own-prediction training; not applicable to a deterministic pose regressor. Not read further.
