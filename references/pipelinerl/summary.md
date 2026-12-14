# PipelineRL (2509.19128)

Read intro, method, lag experiments, related work (main.tex). No code.

Generation and training run concurrently; weights are updated mid-sequence ("in-flight"). Lag = optimizer steps between the behaviour policy and the current policy. Conventional RL does G optimizer steps per generation round, so lag grows to G.
Numbers: Conventional RL with G=8, 16, 32: reward-vs-samples curves "indistinguishable" up to G=32, which is "slower and unstable". Max token lag in PipelineRL much higher (some tokens over 50k samples) yet effective sample size similar to G=8. Setup: Qwen 2.5 7B, 222 optimizer steps; mixed-policy sequences close in KL to on-policy.
Quote: "going too off-policy ... decrease the learning effectiveness" (citing Noukhovitch 2024).

For us: lag up to about 16 steps is fine in LLM RL, 32 is not (7B, with importance weights). Agrees with AReaL's eta of 8 to 16.
