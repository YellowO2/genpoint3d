# SambaMOTR (2024): truncated backprop over own tracks

Training clips of 10 frames, gradients only on the last 5 (3_method.tex l.205-209, 4_experiments.tex l.40, 93-95). A truncated form of serial training: the first frames build the state without gradient, the last frames are trained.

For our design: a middle option between full backprop and our no_grad rollout plus parallel step.

Read: cited lines only.
