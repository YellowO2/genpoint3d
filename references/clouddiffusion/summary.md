# CloudDiffusion (2606.16048)

One-step x0 prediction at t = 200 from a noised scaffold. Scaffold built from the partial scan only (45-minute fine-tune). 209 ms per frame on an RTX 4090 (LiDiff 20.56 s, ScoreLiDAR 4.72 s).
Table cd_compare: squared CD 0.97 versus LiDiff 2.32 and ScoreLiDAR 2.10, but protocols differ, so not unit-comparable. The teacher scaffold used noised ground truth, a leak; the partial-scan scaffold is the fair one.
Quote: "Full DDPM reverse sampling was unstable in our setting" (teacher section).

For us: a one-step model works when the start already looks like the answer. Treat the numbers with care.
Read: abstract, teacher section, table, latency discussion.
