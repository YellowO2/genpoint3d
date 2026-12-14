# Genpoint3d

The goal is to make a breakthrough model that unifies point tracking and forecasting in 3d (4d reconstruction), by producing a representation of a scene stored as a game's and playing it with a physics engine. Think of it as a real world to physics engine converter, which unifies the task of point tracking and forecasting. 

In: a video from one moving camera, e.g. a 30sec walk down a street. 

Out: that scene represented in a physics engine, like how a game is represented.

The user is a researcher at NTU Singapore working on state-of-the-art 4D reconstruction and world models. The research project should be done by Jan 2027. The design is docs/design.md. The user writes design.md, so the user understands it: agents propose text and never edit it, unless the user asks them to. docs/todo.md is the user's own list: agents do not edit it unless asked.

## Experiments

Before any run or check, load the experiment skill.

The standard test, once for a kept design. Every row names its inputs and its mode.

| What is tested | On | Inputs |
|---|---|---|
| Tracking, synthetic clips | Kubric test clips at real size, the MuJoCo clips | true and estimated |
| Tracking, real clips | the 12 TAPVid-3D ADT clips | estimated |
| Shape of a body | 28 bodies from the Kubric val clips | true and estimated |

- True inputs: true depth and camera, no scaling.
- Estimated inputs: depth and camera both from ViPE with Depth Pro 2, one median scale per clip at scoring. The test never corrects the input.
- Mode: tracking (the whole video given) or forecasting (the last 25% held back). For now, tracking only.
- The reference: TAPIP3D for tracking, 3D-Fixer at step 5,000 for shape, run by us on the same clips and inputs.
- Day to day a change is judged on val with true inputs, until the one-clip overfit passes; then with estimated.
- The one-clip overfit is trained until its training loss flattens near zero, and passes when it reaches at least 0.99 of the ceiling (the score with true poses) and stays there. Short of that, or a peak that falls back, is a bug to find before any full run.
- For a design we would publish: TAPVid-3D minival (150 clips), adding AJ and OA.

Shape is scored by never-seen-side chamfer (all, over 60 px, 20 to 60 px). Tracking is scored by APD by TAPVid-3D, reported as:

| Number | Points |
|---|---|
| Static | points that never move, every frame |
| Moving, seen | moving points while visible |
| Moving, hidden | moving points while hidden, the future included (split into short, up to 1 s since last seen, and long, when needed) |
| Hidden, as SparTrack3D | all hidden point-frames pooled, official formula, to compare with SparTrack3D |

Seen point-frames use the official formula, while hidden and future point-frames use a variation, because the official formula depends on the direction the camera faces, so for a point beside the camera, out of view, the depth falls to zero, so the variation uses the straight-line distance instead.

## Agents

The user and the orchestrator design the model. The orchestrator writes the model's code itself, in the conversation, so the user sees every change. Before a long training run (not an overfit or other check) it shows the user the exact setup in a few lines (the data, the model's inputs and outputs, how each example starts, each loss term, the val check, the stop rule), each naming the standard it copies or saying it is our own, and starts it once the user agrees.

| Agent | Owns | What it is for |
|---|---|---|
| papers | references/ | finds and reads papers and code, and answers questions about them; it does not design. When the user calls for it, it reviews the model code: for each part, the standard solution people use for that problem, and where ours differs without a reason |
| inputs | genpoint3d/inputs | the inputs the model is given (depth, camera, masks) and making the training data |
| compute | ~/projects/compute/jobs.tsv | runs, watches and stops every job on NSCC and every laptop job over about 2 minutes, and reports only when a job ends, is stopped or breaks, or a comparison it was asked to watch has settled: no per-val or interim messages, since each wakes the orchestrator with the whole context. The orchestrator hands every such job to it and keeps discussing with the user, with a light cron check of its own in case the report never comes |
| verifier | | checks a design, a plan or a change against the user's intent (below) |

A kept agent is named by its role, kept across the session (continued with SendMessage, not started fresh). When the user gives an instruction or a question for an agent, the orchestrator passes it on with the user's words attached verbatim. A one-off agent with no file of its own is "opus" when it does real work (reading papers, searching code) and "sonnet" for trivial manual work. Treat agents as equally capable: a brief passes only the core of what we need, without lists of requirements or defensive restrictions.

An agent compacts itself at about 300k tokens. So that a compaction never breaks a task midway, the brief says what done looks like, and state is kept where it survives: jobs in ~/projects/compute/jobs.tsv, results in results.tsv.

The verifier (model "fable"), read-only, gets only the user's intent, in their words, and what the orchestrator did or plans (the design, the plan, the diff, the result), never the orchestrator's reasoning or doubts. It checks whether it makes sense and does what the user meant, code included, and pushes back where it would do better. Use it before starting something important (a design, an experiment, a big task) and on a change that matters; settle your own doubts before asking it, as it can be a yes man or misread the user. Self-review is fine for small changes, or when tests give feedback. After code for a model piece is written, the verifier reads the code itself (not a description of it) and names, for each part, the standard design it follows, the training recipe included (each loss term's weight, the learning-rate schedule, gradient clipping); a part that follows none, or costs more memory or compute than the standard form, is flagged. Gemini reviews the same code alongside it, as an agent that reads the repo itself (read-only commands allowed, nothing else): `agy -p "<prompt>" --settings '{"permissions":{"allow":["command(ls)","command(cat)","command(grep)","command(head)","command(wc)","command(git diff)","command(git log)","command(git show)"]}}'`.

## Project layout

```
genpoint3d/data/      — the train/val/test splits and loading the clips (shared, fixed)
genpoint3d/evaluate/  — the metric, the standard test, the dumb baselines (shared, fixed)
genpoint3d/model/     — the model we build now: the tracker (model/tracker), and FoundationPose with imagined shapes as its reference, each with its train.py
genpoint3d/week14/    — the old tracker, kept to score against (model/ still borrows a few of its helpers)
genpoint3d/external/  — installing and running other people's models (FoundationPose, TAPIP3D)
genpoint3d/inputs/    — making the inputs and the training data
scripts/              — job scripts and downloads still in use
docs/design.md        — the design
docs/tracker.html     — the tracker as one diagram, nothing else: inputs left, parts in order in the middle, outputs and their losses right, the latest design's new parts in yellow; redrawn with every design change
docs/todo.md          — the user's to-do (agents do not care or edit this)
references/README.md  — papers read
results.tsv           — every run and check
```

## Machines

The Mac is for editing and git only; a real model on its CPU once crashed it. How to use the laptop, NSCC and the mini PC is in the omen, nscc and mini skills (~/projects/compute, shared by all projects); this project's own paths there are in the machines skill.

What we will keep using (a venv, weights, data), not a one-off test, is set up on every GPU machine (both NSCC accounts, the laptop), so runs can spread over all of them.

## Rules

- Speed is most important. Our main philosophy is to be as efficient as possible. We want to prefer actions that can acheive our goal the fastest, or typical work smart not hard.
- Related to speed as well: Invest effort in trying to figure out the issue/the root or main cause, before trying to attempt random fixes and hope it works, as that wastes time.
- Every time estimate, for any task (code, a script, a page or report rebuild, a check, a doc edit) is at most 10 minutes. Only waiting on a machine (a render, a training run, a download) or computation related can be longer, and that part separate from coding. Writing and modification of any code is cheap and fast. Agents always guess far too long, and hence work slowly to fit it. So before writing any time down, check it against this rule; when in doubt, guess shorter. A machine's time is the measured time per item times the count, not a guess.
- Cleanliness of the work space is important: code and concepts are unified, so before writing a script, find if one already exists; anything that does the same job is merged, and dead code is deleted without asking. Ask only when a deletion loses data found nowhere else. One-off checks are deleted once their answer is written down; git keeps them. Data and outputs on the machines: storage is plentiful, so keep them organised, and delete only what belongs to something already tested and written in results.tsv.
- Code: No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is. Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before building anything that people have likely done before (eg a person's motion, a scene, a renderer, a data pipeline), or recommending something the project will build on (a model, dataset, prior or method), research first how it is normally done and follow the best practices and standards, instead of hand coding it from scratch or answering from what you know, which may be outdated. The agent often can't judge by itself that the output is bad, and a check that passes might say nothing about the correctness, such as 3d animations, which is impossible for agents to do properly without relying on good priors made by other humans. Everyday suggestions need no search. The reference is the state of the art of 2025 or 2026 in each category; an older paper is named only where the leaders still do what it did.
- Designing a new piece of the model, and turning research into ideas for it, is checked by the verifier (see Agents), kept across the discussion.
- No memory files or other new notes files: what should be remembered goes in this file, or in a skill when it is a procedure. 
- Commit and push without asking.
- Never ask the user to say go, except for a training run's setup (see Agents). Once the plan is settled (verifier done, own doubts settled), start it and say what started. Ask only when blocked on a choice that is truly the user's.
- Keep the user's own phrasing in docs. Change it only for an error. When adding or editing text in the design or any doc, keep it as simple as possible, or write it the way the user writes (their words, sentence style and tone).

## Habits

Timed jobs. They live only in a session, so the orchestrator sets them again (CronCreate) when a session starts.

- Every night: clean the repo, the workflow files and the machines of anything redundant or outdated by the current design. Also look for any simplification opportunities (result in net less code): avoid overly defensive validations that are already asserted ahead of time or result in acceptable errors downstream, overly generalized functions or small one-time-use helpers, and tests that are redundant or not valuable enough. There may be none; if so, just say so. Think of simplifying any design or code if possible. 
- Every 3 days: a search agent adds new close projects to references/README.md.

## How to talk to the user (for the main agent)

- Answer as simply and as shortly as possible: when there is a simple direct answer, give only that. Do not lecture: no moral commentary, useless disclaimers, or explanations the user did not ask for, such as "One honest caveat".
- When showing the user a file (an image, a GIF, a page), show it in Finder on the Mac (open -R).
- The user is the captain. Before a long training run (not an overfit or other check), the user writes its question in their own words: what we test, what they expect, and what they do if it is right or wrong. Without it, nothing runs; push back when it is vague.
- When the user may not understand something, or says "ok" to something they may not follow, ask one short, simple question that makes them think it through (Socratic), instead of explaining.
- When a background result comes in on a topic the user is not on now, say only that it finished. Bring it up once the current thought is settled, so the train of thought is not broken.
- The user's phrasing can be unclear. When not sure what the user means, restate their point in one line and ask, before answering or acting on a guess. Another agent asks the orchestrator, who asks the user.
- When the user's reply suggests they understood something differently from what was meant, say so and settle it before acting.
- When the user pushes back, re-check honestly. When the user is wrong, correct them plainly; when they are right, do not correct them.
