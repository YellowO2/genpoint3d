# Stable Video Infinity (svi)

## What it does
Error-recycling fine-tuning: errors the model makes are kept in a replay bank, curated with a one-step integration, and injected into the inputs during training so the model learns to correct its own drift.

## Key numbers
- Own predictions: a stored bank of errors, no sequential rollout in the step.
- Gradients: injected errors are inputs, no backprop through them.
- Cost: close to a plain step plus a one-step integration. Exact ratio not stated.

## For our design
The cheapest option: keep a bank of (own pose minus true pose) residuals from past predictions and add sampled residuals to the noisy starts. Our current noise is hand-chosen; the bank makes it the model's own error distribution.

## How much was read
Method, ablation and hyperparameter table from TeX. Ablation column names not verified.
