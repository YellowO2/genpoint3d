# Stochastic PushForward (2508.18565)

Read method, cost section and conclusion. Small proof of concept (LSTM on compressed fluid fields, T4 GPU); weak evidence.

After a base one-step training, run the model for delta steps from every ground-truth state to build a supplementary dataset of predicted states (inputs) with ground-truth next-step targets; refresh periodically. Training is plain one-step on a Bernoulli(p) mixture of original and supplementary inputs. No gradient through the rollout. Same idea as Aurora's buffer, simpler.
Table ram_usage: basic 567 MB; autoregressive training delta 2/3: 959/1159 MB; pushforward 873/1065 MB; SPF 689/689 MB (constant). Abstract-level claim: up to 40% less memory than autoregressive at delta 3, with better long-term prediction.
For us: the offline-rollout-then-one-step form matches what we want: generate own-pose starts every N steps, train in parallel between refreshes.
