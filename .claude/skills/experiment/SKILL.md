---
name: experiment
description: The experimentation loop - define the question, find the fastest test, warm start and its reference, run through the compute manager, val against the reference, the standard test once, the results.tsv row; who writes, checks, builds and runs it, and the shared data and scoring. Use before any training run or check.
---

# Experiment

These steps help keep the work clean, verifiable and fast, to ensure iterations are working to narrow the solution space. For anything that has to be run to find something out:

1. The orchestrator writes the test.
   - The question: the purpose, the hypothesis, what we expect the result to be, and how it changes what we do next.
   - The fastest test. Speed is extremely important. Before running, think of how the runs/training can be optimised, or quicker ways to test the hypothesis without even training. If a faster solution exists, it should always be preferred: the smallest input that can show the effect (one clip when one clip does), the fewest runs, an earlier result reused when its settings match. An optimisation can likely benefit future experiments as well. After all, as said by a wise man, give me six hours to chop down a tree and I will spend the first four sharpening the axe.
   - Whether it is worth running: only what can change a decision or an insight. No repeats, sweeps or rescoring for their own sake.
2. The verifier gives it a quick check, under a minute, from the test and results.tsv: is it needed, do we already have the answer, can it be faster.
3. The orchestrator builds it (the inputs agent builds training data). For a training run, it shows the user the exact setup first (the data, how each example starts, the loss, the val check, the stop rule) and starts it once the user agrees.
4. The compute manager runs and watches it. The request says the question and what its answer changes, which earlier result it reuses or "none, checked", the command, how long it should take, when its first log line is due and its stop rule, which names the answer and not only a broken run (e.g. "stop if sampling is under a third of the time per body"). Every training loop (a model's train.py) stops when val has not improved over the last three vals and keeps the best step, so it works with nobody watching. When the compute manager sees a run has already answered its question, it tells the orchestrator at once. A broken run it stops itself.
5. The result goes back to whoever wrote the test, and one row goes in results.tsv, marked keep or discard (a check that trains nothing: test "check"). The row says three things, each short: why (what the run is for, and which model, by the user's name for it), result (the numbers that answer it, plus a training run's peak GPU memory and seconds a step, with the GPU and frames), implies (what it means, and what we did because of it).

## The ladder

Before any long training, go down this list and say for each rung whether it can answer the question sooner. A rung that applies runs before the long run; a design climbs to a full run only after the rungs below it pass. From Karpathy's "A Recipe for Training Neural Networks", Google's "Deep Learning Tuning Playbook" and Ng's "Machine Learning Yearning".

1. No training: give a part the true value (true poses, true owners, true inputs) and see how much the score moves. It finds which part is the gap.
2. Overfit one clip: a bug check. Trained until its loss flattens near zero, it passes at 0.99 of the ceiling (the score with true poses).
3. Overfit a small set (about 32 train clips): can it fit many clips at once, so it has to read the inputs instead of memorising one motion. Same pass as one clip; below week 14's 0.912 val is clearly a design cause.
4. A short run at small scale (fewer frames, lower resolution, a smaller model), against a reference at the same steps, stopped once the gap is clear.
5. The full run, only for the winner, with variants in parallel on free GPUs.

## Training runs

- A run that trains a model is named by the user: propose what it is and ask for its name; if the user is not here, do not wait, start under a plain placeholder and ask later. A check that trains nothing is named as a short clear sentence of what it asks, e.g. week14_static_low_cause.
- Do not train from scratch when a trained model exists: warm-start from the latest kept model, with a new part's last layer at zero so the model begins as the trained one. The reference is the same trained model continued for the same extra steps without the change; the change counts only if it beats that. A loss from a warm start does not settle it when the change cannot start as a no-op, changes how it learns (loss, data, learning rate), or its new weights barely moved; re-test that from scratch at small size.
- Val picks between changes, never the test. The order has settled once the gap is past its +- and has not shrunk over the last three vals; a gap smaller than a score's +- is not a result. A kept design gets the standard test once.
- A loss that will not go down means a bug, not slow learning. Never give "more training steps" as the cause of a gap; look for the design cause.

## Shared data and scoring

Experiments change only the model's files. genpoint3d/data (the train/val/test splits, by whole clip, and loading the clips) and genpoint3d/evaluate (the metric, the dumb baselines and the standard test) are shared by every model, so scores stay comparable. They change between experiments, never during one. Every run says its input setting (`--input true` or `estimated`) and its mode (`--mode tracking` or `forecasting`), as the standard test in AGENTS.md defines them; a comparison is only valid between runs with the same two.

## Lessons from earlier runs

Each is in results.tsv with its evidence.

- A network ignores an input unless that input beats its own guess in the training data: a learned trust needs clips where each side is the better one.
- A memory or reference refreshed at the model's own estimate learns its own error. Weight by freshness, keep an anchor.
- Frame-to-frame chaining drifts without an anchor: post-train on its own rollouts mixed with noisy true poses, at a tenth of the learning rate. Its own poses alone at the full rate fall back.
- A pose fitted to few seen points (under about 16) is worse than a guess: give the network the fit's uncertainty.
- A part that starts at zero can only grow about learning rate x steps: check that against the size it needs before launching.
- To test whether a network reads the image, swap in another clip's video. Deleting layers is a bad control.
- At every val, score some train clips with the same scorer: train low means it cannot fit, train high and val low means it does not carry over. The running train loss is not comparable.
- A backward pass runs in video time, not on the clip played backwards.
- A state that starts at zero must mean "unknown", not a value.
- In free flight a body keeps its angular momentum, not its spin.
