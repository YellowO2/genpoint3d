# Genpoint3d

The goal is to make a breakthrough model that unifies point tracking and forecasting in 3d (4d reconstruction), by producing a representation of a scene stored as a game's and playing it with a physics engine. Think of it as a real world to physics engine converter, which unifies the task of point tracking and forecasting. 

In: a video from one moving camera, e.g. a 30sec walk down a street. 

Out: that scene represented in a physics engine, like how a game is represented.

The user is a researcher at NTU Singapore working on state-of-the-art 4D reconstruction and world models. The research project should be done by Jan 2027. The design is docs/design.md. The user writes design.md, so the user understands it: agents propose text and never edit it, unless the user asks them to. docs/todo.md is the user's own list: agents do not edit it unless asked.

## Experiments

Before any run or check, load the experiment skill: the loop, the three agents and the harness.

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
- For a design we would publish: TAPVid-3D minival (150 clips), adding AJ and OA.

Shape is scored by never-seen-side chamfer (all, over 60 px, 20 to 60 px). Tracking is scored by APD by TAPVid-3D, reported as:

| Number | Points |
|---|---|
| Static | points that never move, every frame |
| Moving, seen | moving points while visible |
| Moving, hidden | moving points while hidden, the future included (split into short, up to 1 s since last seen, and long, when needed) |
| Hidden, as SparTrack3D | all hidden point-frames pooled, official formula, to compare with SparTrack3D |

Seen point-frames use the official formula, while hidden and future point-frames use a variation, because the official formula depends on the direction the camera faces, so for a point beside the camera, out of view, the depth falls to zero, so the variation uses the straight-line distance instead.

## Lanes

The user and the orchestrator design the model. The work is split into lanes. Each lane has its own owner agent, kept across the session (continued with SendMessage, not started fresh), working only in its own folders, so lanes run in parallel without editing the same files. The orchestrator talks to the user, starts and steers the lanes, and owns the shared files (AGENTS.md, the skills, the reports); a lane only adds its own rows to results.tsv. Every message to the user about a lane starts with its name. When the user gives an instruction or a question for a lane, the orchestrator passes it on with the user's words attached verbatim, in case the orchestrator mixed up or lost the user's actual meaning. A lane builds what its brief says; who writes and checks the brief is in the experiment skill.

| Lane | Owns | What it is for |
|---|---|---|
| papers | references/ | finds and reads papers and code, and answers questions about them; it does not design |
| inputs | genpoint3d/inputs | the inputs the model is given (depth, camera, masks) and making the training data |
| tracking | genpoint3d/network, genpoint3d/train | the network for tracking points related, and its score against TAPIP3D |
| shape | genpoint3d/shape | the reconstructing shapes related |

A kept agent is named by its role (compute, shape, papers), not by its first task.

The compute manager (agent "compute") runs, watches and stops every job on NSCC and every laptop job over about 10 minutes. A lane hands its run request to the orchestrator, who passes it on, and never watches a job itself; the compute manager reports back when a job ends, is stopped or breaks. Everything running is in ~/projects/compute/jobs.tsv.

A one-off agent with no file of its own is "opus" when it does real work (reading papers, searching code) and "sonnet" for trivial manual work.

A lane agent compacts itself at about 300k tokens (autoCompactWindow in its agent file). So that a compaction or a restart never breaks a task midway, the orchestrator's brief says what done looks like, and the agent keeps its state where it survives: jobs in ~/projects/compute/jobs.tsv, results in results.tsv, and when asked for a handover it says what is done with numbers, what is running and how to finish it, files changed, what failed, the next step.

Tracking and shape might eventually be one network, trained end to end. For now they are separate lanes; when they merge, they become one lane.

Separate the builder and the verifier. The lane's owner builds. For a change that matters, a second agent (model "fable") in a fresh thread, read-only, checks whether the result does what the user asked for: it gets the user's ask and the diff, never the builder's reasoning, as a model reviewing its own work in the same thread is biased by its own previous output. Self-review is fine for small changes, or when tests give feedback.

## Project layout

```
genpoint3d/harness/   — the fixed harness (do not modify)
  run.py              — the training loop: seed, clip order, steps, val against the reference
  score.py            — the metric
  splits/, clips.py   — the train/val/test clips and their loading
  baselines.py        — the dumb baselines
  standard_test.py    — the standard test
genpoint3d/           — the model: Model() with train_step and predict (experiments modify this)
scripts/              — live scripts
docs/design.md        — the design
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
- Cleanliness of the work space is important: code and concepts are unified, so before writing a script, find if one already exists; anything that does the same job is merged, and dead code is deleted without asking. Ask only when a deletion loses data found nowhere else. One-off checks are deleted once their answer is written down; git keeps them.
- Code: No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is. Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before building anything that people have likely done before (eg a person's motion, a scene, a renderer, a data pipeline), or recommending something the project will build on (a model, dataset, prior or method), research first how it is normally done and follow the best practices and standards, instead of hand coding it from scratch or answering from what you know, which may be outdated. The agent often can't judge by itself that the output is bad, and a check that passes might say nothing about the correctness, such as 3d animations, which is impossible for agents to do properly without relying on good priors made by other humans. Everyday suggestions need no search.
- Designing a new piece of the model, and turning research into ideas for it, is done against a rival: an agent (model "fable") that pushes back, gives a different opinion and tries to beat the idea, kept across the discussion. It may decline a question it finds trivial or unsuitable. Checking a test or code is the verifier's job (see Lanes), not rival work. Before starting something important (an experiment, a verification, a big task), have the rival quickly review the plan or the agent's brief, given only the user's intent and the plan, never your own questions (a doubt you already have, you settle before starting): the agent can be a yes man, misread the user, or start before the idea is thought through.
- No memory files or other new notes files: what should be remembered goes in this file, or in a skill when it is a procedure. 
- Commit and push without asking.
- Never ask the user to say go. Once the plan is settled (rival done, own doubts settled), start it and say what started. Ask only when blocked on a choice that is truly the user's.
- Keep the user's own phrasing in docs. Change it only for an error. When adding or editing text in the design or any doc, keep it as simple as possible, or write it the way the user writes (their words, sentence style and tone).

## Habits

Timed jobs. They live only in a session, so the orchestrator sets them again (CronCreate) when a session starts.

- Every night: clean the repo, the workflow files and the machines of anything redundant or outdated by the current design. Also look for any simplification opportunities (result in net less code): avoid overly defensive validations that are already asserted ahead of time or result in acceptable errors downstream, overly generalized functions or small one-time-use helpers, and tests that are redundant or not valuable enough. There may be none; if so, just say so. Think of simplifying any design or code if possible. 
- Every 3 days: a search agent adds new close projects to references/README.md.

## How to talk to the user (for the main agent)

- Answer as simply and as shortly as possible: when there is a simple direct answer, give only that. Do not lecture: no moral commentary, useless disclaimers, or explanations the user did not ask for, such as "One honest caveat".
- When a background result comes in on a topic the user is not on now, say only that it finished. Bring it up once the current thought is settled, so the train of thought is not broken.
- The user's phrasing can be unclear. When not sure what the user means, restate their point in one line and ask, before answering or acting on a guess. A lane agent asks the orchestrator, who asks the user.
- When the user's reply suggests they understood something differently from what was meant, say so and settle it before acting.
- When the user pushes back, re-check honestly. When the user is wrong, correct them plainly; when they are right, do not correct them.
