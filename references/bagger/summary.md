# BAgger (bagger)

## What it does
DAgger-style aggregation for AR video: roll the model out offline, correct the rollouts (including reversed rollouts), add them to the training set, and retrain in rounds.

## Key numbers
- Own predictions: offline rollout rounds, stored in a growing dataset.
- Gradients: none through rollouts; ordinary teacher-forced training on the aggregated data.
- Cost: rollout cost paid once per round, not per step. Exact ratio not stated.

## For our design
A cheaper alternative to a rollout before every step: roll out the whole training set every N steps, store the own-pose starts, and train from them.

## How much was read
Method, experiments and supplement from TeX. Table numbers not recorded here.
