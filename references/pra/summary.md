# PRA, parallel rollout approximation (pra)

## What it does
Pixel-space AR image generation. Instead of a sequential rollout, perturbed intermediate states are decoded by a causal decoder into inference-like inputs, and a second parallel AR pass runs on those with stop-gradient.

## Key numbers
- Own predictions: one extra parallel forward, no sequential loop.
- Gradients: stop-gradient on the decoded inputs. Loss is flow matching plus a reconstruction term, equal weights.
- Cost: "an additional parallel AR forward". Exact ratio not found.
- Exact rollout is noted in a commented line as over 100 times slower in their setting.

## For our design
A way to get approximate own-pose starts in one parallel pass. Resampling Forcing finds parallel worse than sequential, so this is a speed trade.

## How much was read
Method and training algorithm. Input ablation and the appendix alignment diagnostics were not read.
