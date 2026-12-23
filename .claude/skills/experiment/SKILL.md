---
name: experiment
description: The experimentation loop - check results.tsv, define the question, find the fastest test, warm start and its reference, run through the compute manager, val against the reference, the standard test once, the results.tsv row; who writes, checks, builds and runs it, and the shared data and scoring. Use before any training run or check.
---

# Experiment

For anything that has to be run to find something out. Each step is a gate: answer it in a line or two before going to the next.

1. Do we already know? Search results.tsv for the question. If a row answers it, or a run with the same settings exists, use it and stop.
2. The question: the hypothesis, what we expect, and what we do if it is right and if it is wrong. If both lead to the same next step, do not run it. A cause not yet tested is a guess: say so, and make it the question instead of stating it.
3. The cheapest test. Go down the ladder and take the first rung that can answer it:
   1. No training: give a part the true value (true poses, true owners, true inputs), or read a trained model's outputs, and see how the score moves. It finds which part is the gap.
   2. Overfit one clip: a bug check. Trained until its loss flattens near zero, it passes at 0.98 or more, with the maximum checked to be close to 1 first (below), and stays there.
   3. Overfit about 32 train clips: can it read the inputs instead of memorising one motion. Same pass; below week 14's 0.912 val is a design cause.
   4. A short run at small scale (fewer frames, lower resolution, a smaller model), against a reference at the same steps, stopped once the gap is clear.
   5. The full run, only for the winner, and only once rung 2 passes.

   Then cut it down: the fewest runs (for two add-ons, A and A+B), the smallest input, and a warm start from the latest kept model (`--init`, a new part's last layer at zero so it begins as the trained one), whose reference is the same model continued for the same steps without the change; a new reference only when no earlier run already is one. A speed-up that makes every later test faster comes first (docs/optimise.md). After all, as said by a wise man, give me six hours to chop down a tree and I will spend the first four sharpening the axe.
4. The verifier checks steps 1 to 3, under a minute, against results.tsv: is it needed, do we already have the answer, can it be faster.
5. Run it. The orchestrator builds it, changing only the model's files (genpoint3d/data and genpoint3d/evaluate change between experiments, never during one). A check is named as a short sentence of what it asks, e.g. week14_static_low_cause. The compute agent runs and watches it. The request says the question, the earlier result it reuses or "none, checked", the command, how long it should take, when its first log line is due, and a stop rule that names the answer, not only a broken run (e.g. "stop if sampling is under a third of the time per body"). A loss that will not go down means a bug: stop and find it. Every training run prints a val number from its start, and is looked at about every 20 minutes, the first look within 5 minutes of its first log line; stop it as soon as the curve or the val shows it will not beat its reference, never letting a run finish that has already answered.
   While it runs, read its train and val scores at every val and compare them with an earlier run at the same point. If it is clearly behind, start looking for the cause then, not when it ends, and tell the user.
6. Judge it on val, never the test. A gap within its +- is not a result; the order has settled once the gap is past its +- and has not shrunk over the last three vals. A loss from a warm start does not settle it when the change cannot start as a no-op, changes how it learns (loss, data, learning rate), or its new weights barely moved; re-test that from scratch at small size. Never give "more training steps" as the cause of a gap; look for the design cause. A kept design gets the standard test once.
7. One row in results.tsv, marked keep or discard (a check that trains nothing: test "check"). Each short: why (what the run is for, and which model), result (the numbers that answer it, plus a training run's peak GPU memory and seconds a step, with the GPU and frames), implies (what it means, and what we did because of it).

## Check the maximum first

Before any overfit, put every true value in (true shape, size, turn, place, ground, camera) and score it with the same code. The answer is perfect, so the score must be very close to 1, at least 0.98. If it is lower, something in our code is wrong: find it and fix it before training anything. Never explain it away (small objects, few pixels, coarse cells) without a test that proves it, never lower the pass mark to a measured maximum, and never call a design correct because an overfit reached one.

On 22 Dec 2026 the maximum came out as 0.90 and was explained by small and thin objects. The cause was a bug: labels shrunk from 512 to 384 by nearest copying sit up to a pixel off the rays we draw along. With the right rays the true meshes score 1.000 on all five clips.

## How to overfit, and how to train for real

They are set up differently (Karpathy's recipe, Google's tuning playbook, FSDL lecture 7; the table is in references/README.md, training guides).

| | Overfit | Real training |
|---|---|---|
| Clips a step | the same few, with the same frames, all of them in every step | about 8 or more |
| Learning rate | constant, lowered if the loss swings | warmup, then falling to 0 |
| Weight decay, dropout, augmentation | off | on (weight decay about 0.05, none on norms and embeddings) |
| What is taught | one part first (the outline), the next added once it is near perfect | everything |
| Pi4 | frozen, then its ends learning | about 1.5e-5 to 3e-5 (Pi4's own is 1.5e-5), joining after the new part has started |

One part at a time is for finding what is broken, not a rule for the real training. The closest model to our data size (SM4RT, about 6,000 clips) saw each clip 100 times, so 7 hours on the laptop (about 7 times) compares versions and is not a finished model.

On 23 Dec 2026 version 7 was stuck at 0.70 on five clips, taught everything at once, one random clip a step, with the rate falling to 0. The outline alone, in runs of 2.5 minutes, showed that squeezing the brain's 2048 numbers a patch to 256 before reading them cost it 0.82 against 0.90.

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
