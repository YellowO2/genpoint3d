# Deep Learning Tuning Playbook (Google Research and Harvard, 2023, last commit June 2024)

Source: github.com/google-research/tuning_playbook README (cloned in repo/)

What it does

How to tune a deep net in practice. Start from a simple configuration that works. Run rounds of experiments, each with one narrow goal. Before adopting a change, separate the hyperparameter under study ("scientific") from the ones to re-tune for each setting ("nuisance") and the ones held fixed.

Rules, by stage

Design-stage runs (exploration):
- Architecture and optimizer:
  - Reuse a model that already works.
  - Reproduce the paper closest to the problem as the starting point.
  - Use the most popular optimizer for this kind of problem.
- Initial configuration: simple, fast, cheap. "start with a constant learning rate before adding fancy decay schedules" (Choosing the initial configuration). Start with a smaller model.
- One goal per round: "if we try to add multiple features ... we may not be able to disentangle" (Choosing the goal).
- The learning rate is a nuisance hyperparameter. To compare two designs fairly, tune it for each. With a fixed LR, the conclusion holds only at that LR (Identifying scientific, nuisance, and fixed hyperparameters).
- Spend most of the time on insight (exploration), not on greedy val gains.
- Training curves, for at least the best runs. Check for:
  - val rising (overfitting);
  - high step-to-step variance late in training;
  - still improving at the end (compute-bound);
  - saturated long before the end.
  - Training loss rising usually means a bug.
- Variance between runs: run the best trial N times to measure retrain variance after major changes. Adopt a change only if its gain beats that variance and outweighs the complexity it adds.
- Checkpoints: keep the N best checkpoints, choose retrospectively, no early stopping needed (Saving checkpoints).
- Instability:
  - Log the unclipped gradient norm every step.
  - Set the clip near the 90th percentile of those norms.
  - "having >50% of the updates getting clipped" is extremely aggressive, a disguised LR cut; lower the LR instead (Gradient clipping).
  - Warmup is for early instability.
  - To catch early blow-ups, evaluate every step for about 500 steps at 2x the LR.
  - Normalization goes inside the residual.

Final run (after exploration):
- A decay schedule matters: "it's important to have some (non-constant) schedule and that tuning it matters". The default is linear or cosine decay (FAQ, decay schedule).
- Bayesian optimization over the narrowed search space (After exploration concludes).
- Check on the test set.
- Choosing the step budget (Determining the number of steps).
- Hand-tuned schedules (pause on a plateau, resume with a lower LR) are "brittle and not easily reproducible". Automate them or avoid them.

What it means for us
- It agrees with Karpathy: constant LR in the starting configuration, decay tuned once the design is settled.
- It warns that a design comparison at one fixed LR is a comparison at that LR only.
- For our clip of 1.0: read the logged gradient norms. If more than half of the steps are clipped, the clip is acting as a lower LR.

How much was read: the whole README except the batch-size subsections, quasi-random search, the Adam FAQ and the update rules.
