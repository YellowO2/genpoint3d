# Aurora (2405.13063), roll-out fine-tuning only

Read Methods training stages and Supplementary "Roll-out fine-tuning" and fine-tuning paragraphs (Nature.tex, Nature_SM.tex).

Problem: backprop through long autoregressive rollouts of a 1.3B model is impossible. Solution: pushforward trick (gradient only through the last step, citing MP-PDE) plus an in-memory replay buffer. Each training step: sample an initial condition from the buffer, predict one step (with grad), write the prediction (plus its next target from the dataset) back to the buffer. Every K=10 steps a fresh dataset sample enters the buffer. So rollouts are generated one step at a time during normal training, at no extra cost, and the buffer holds predictions from a mixture of older model versions. Short-lead stage first: 1 to 2 full rollout steps with backprop through both (8k steps, 8 GPUs; 0.1 degree only one step). Then LoRA on attention linears, constant lr 5e-5.
Numbers: 0.25 deg: buffer 200 per GPU, 20 GPUs (4000 total), 13k steps; 0.1 deg: buffer 20 per GPU, 32 GPUs, 6.25k steps; CAMS 16 GPUs x 200, 6.5k steps. Schedule: first 5k steps buffer keeps only lead times up to 4 days, 4 to 10 days allowed after.
Quote: "train at all roll-out steps without extra memory or speed penalties".
Staleness: a buffered prediction is reused until it is sampled again (a prediction is used as a start about once, then replaced by its own next step); stale by up to buffer size / batch steps. No ablation of staleness in what I read.

For us: this is the closest cheap recipe. Keep a buffer of (pose_t predicted, target_t+1) pairs; each step trains on parallel clips whose starts come from the buffer, writes the new predictions back; refresh with true-start samples every few steps. Cost equals one plain step; a start's drift depth grows one step per reuse; curriculum on depth.
