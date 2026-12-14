# CAT-K (catk)

## What it does
Closed-loop supervised fine-tuning for driving sim agents. Roll the model out, at each step pick the closest of the top-K tokens to the ground truth, and train with cross-entropy against a recovery target in one parallel pass.

## Key numbers
- Own predictions: one sequential rollout (Alg 1) with closest-among-top-K choice, then one parallel pass.
- Gradients: none through the rollout, cross-entropy only.
- Cost: one rollout plus one parallel step, stated in the main text and appendix. Ratio not recorded.

## For our design
Same recipe as ours. The rollout picks the sample nearest the truth, so the start stays inside the true path instead of drifting to a bad start.

## How much was read
Alg 1, equations, ablation table, cost lines. Ablation column headers not verified.
