---
name: experiment
description: The experimentation loop - check results.tsv, define the question, find the fastest test, warm start and its reference, run through the compute manager, val against the reference, the standard test once, the results.tsv row; who writes, checks, builds and runs it, and the shared data and scoring. Use before any training run or check.
---

# Experiment

For anything that has to be run to find something out. Reread this file before every run: a long chat forgets it.

## The rules that stop a run

1. Perfect answers, scored by the same code, give at least 0.98. If not, our code is wrong: fix it before training anything.
2. An overfit takes the same videos and the same frames in every step, with no weight decay.
3. At every score, look at how much of the gap to 1 has closed since the last one. If at that pace it will not reach 0.98 within the planned steps, stop at once and find the cause. Do not wait for it to end.
4. No real training until the overfit reaches 0.98. Its output is also opened beside the truth with viewer/view.py, for the user to look at and judge what is wrong.
5. No run starts without the speed agent's yes (scripts/run_gate.py blocks it). If it says no, do not start it: the user decides.

## 1. Before running

- Do we already know? Search results.tsv. If a row answers it, or a run with the same settings exists, use it and stop.
- The question: what we expect, and what we do if it is right and if it is wrong. If both lead to the same next step, do not run it. A cause not yet tested is a guess: say so, and make it the question.
- The cheapest test, the first of these that can answer it:
  1. No training: give a part the true value, or read a trained model's outputs, and see how the score moves. It finds which part is the gap.
  2. Overfit a few clips: a bug check (section 2).
  3. Overfit about 32 train clips: can it read the inputs instead of memorising one motion. Same pass.
  4. A short run at small scale (fewer frames, lower resolution, a smaller model) against a reference at the same steps, stopped once the gap is clear.
  5. The full run (section 3), only for the winner.
- Cut it down: the fewest runs (for two add-ons, A and A+B), the smallest input, and a warm start from the latest kept model (`--init`, a new part's last layer at zero). Its reference is the same model continued for the same steps without the change; make a new one only when no earlier run is one. A speed-up that makes every later test faster comes first (docs/optimise.md): give me six hours to chop down a tree and I will spend the first four sharpening the axe.
- Send the above to the speed agent: the run's name, the command, the time, what we do if it works and if it does not. It searches results.tsv itself. Its yes counts for one start, with RUN=<name> in front of the command.

## 2. The overfit

First the maximum: put every true value in and score it. Never explain a low one away (small objects, few pixels, coarse cells) without a test that proves it, never lower the pass mark to a measured maximum, and never call a design correct because an overfit reached one. On 22 Dec 2026 a maximum of 0.90 was explained by small objects; the cause was a bug, labels up to a pixel off the rays.

Then train it, set up as in the table. It passes at 0.98 and stays there. When it is stuck, teach one part alone, in runs of a few minutes, and look at what is wrong in its output (which objects, which pixels) before changing anything.

| | Overfit | Real training |
|---|---|---|
| Clips a step | the same few, with the same frames, all of them in every step | about 8 or more |
| Learning rate | constant, lowered if the scores swing | warmup, then falling to 0 |
| Weight decay, dropout, augmentation | off | on (weight decay about 0.05, none on norms and embeddings) |
| What is taught | one part first, the next added once it is near perfect | everything |
| Pi4 | frozen, then learning | about 1.5e-5 to 3e-5 (Pi4's own is 1.5e-5), joining after the new part has started |

The table comes from Karpathy's recipe, Google's tuning playbook and FSDL lecture 7 (references/README.md, training guides).

## 3. The real training

- The orchestrator builds it, changing only the model's files (genpoint3d/data and genpoint3d/evaluate change between experiments, never during one). A check is named as a short sentence of what it asks, e.g. week14_static_low_cause.
- The compute agent runs and watches it. The request says the question, the earlier result it reuses or "none, checked", the command, how long it should take, when its first log line is due, and a stop rule that names the answer, not only a broken run.
- It prints a val number from its start. Look within 5 minutes of the first log line, then about every 20 minutes. At every val compare train and val scores with an earlier run at the same point. If it is clearly behind, look for the cause then and tell the user; stop it as soon as it has answered.
- The closest model to our data size (SM4RT, about 6,000 clips) saw each clip 100 times, so 7 hours on the laptop (about 7 times) compares versions and is not a finished model.

## 4. After

- Judge on val, never the test. A gap within its +- is not a result; the order has settled once the gap is past its +- and has not shrunk over the last three vals.
- A loss from a warm start does not settle it when the change cannot start as a no-op, changes how it learns (loss, data, learning rate), or its new weights barely moved: re-test from scratch at small size.
- Never give "more training steps" as the cause of a gap without a test; look for the design cause.
- A kept design gets the standard test once.
- One row in results.tsv, marked keep or discard (a check that trains nothing: test "check"). Each short: why (what the run is for, and which model), result (the numbers that answer it, plus a training run's peak GPU memory and seconds a step, with the GPU and frames), implies (what it means, and what we did because of it).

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
- A tool's measured time is checked against the time its paper or repo reports for the same job; far slower means our setup is at fault, not the hardware (SuperFit: one fit alone matched the paper, 8 sharing a GPU without MPS took turns and one step went from 1 s to 330 s).
