# The Smol Training Playbook (Hugging Face, 2025)

Source: huggingface.co/spaces/HuggingFaceTB/smol-training-playbook (article.mdx in the Space's files). A sonnet agent read it for us, not us. It was written for training SmolLM3, but its rules for ablations carry over.

What it does

The newest widely used guide of this kind. It explains how they ran more than 100 small ablations ahead of one long final run. Ablations and debugging took 161k GPU hours, against 276k for the main run.

Rules, by stage

Design-stage runs (ablations):
- An ablation needs speed and reliability: "If metrics can't distinguish setups early, ablations reveal little."
- "Change one thing at a time. Keep everything else identical." Combine the winners afterwards and test the combination.
- "Never change anything unless you've tested that it helps." This includes two-line commits.
- "If something hurts at small scale, you can confidently rule it out." A gain needs a longer run to confirm it.
- Validate the evaluation first, by reproducing published numbers.
- Choose metrics that are monotonic in training, have low noise across seeds and rank setups consistently. Rerun with other seeds to see the spread, when compute allows.
- Ablation baseline: AdamW, clip 1.0, warmup a fixed 1 to 5 percent of the steps.

Learning-rate schedule (section "Learning Rate Schedules: Beyond Cosine Decay"):
- WSD (warmup, stable, decay) holds a constant LR and decays only over the last 10 to 20 percent. It matches cosine, and it lets you extend a run mid-way or "decay early to get a clearer view of training progress".
- During the stable phase WSD trails cosine, and it catches up only in the decay. So compare stable-phase checkpoints with each other, or "Apply a decay to the WSD checkpoint for a fair comparison". Never compare a stable checkpoint with a decayed one.

Final run:
- WSD with a 10 percent decay, weight decay 0.1 (none on embeddings), clip 1.
- A preflight checklist: evaluations automated, resume tested, loss, gradient norm and throughput logged.
- On a loss spike, rewind and skip the bad batches, or tighten the clip for a while.

What it means for us
- It supports the user's split: constant LR for design-stage runs, compared mid-run, with decay only in the final run.
- If we ever decay one run, decay its rival too before comparing them.
- It has no loss-at-init check and no overfit-one-batch step. Karpathy covers those.

How much was read: the ablation setup and rules sections, the optimizer and learning-rate sections, stability, and the training marathon sections. Not read: data, tokenizer, infrastructure, post-training.
