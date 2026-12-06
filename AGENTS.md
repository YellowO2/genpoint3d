# Genpoint3d

The goal is to make a breakthrough model that unifies point tracking and forecasting in 3d (4d reconstruction), by producing a representation of a scene stored as a game's and playing it with a physics engine. Think of it as a real world to physics engine converter, which unifies the task of point tracking and forecasting. 

In: an ordinary video from one moving camera, nothing else (no depth, no camera path); a one-minute walk down a street, say. 

Out: that scene as a world in a physics engine, like how a game is represented. It may be thought of as a real world to GTA converter.

The user is a researcher at NTU Singapore working on state-of-the-art 4D reconstruction and world models. The research project should be done by Jan 2027. The design is docs/design.md. docs/todo.md is the user's own list: agents do not edit it unless asked.

## Experiments

Before any run or check, load the experiment skill: the loop, the three agents and the harness.

The standard test: the 12 TAPVid-3D ADT clips (real) and Kubric test clips at real size (synthetic). Our metric of choice for now is APD by TAPVid-3D, reported as:

| Number | Points |
|---|---|
| Static | points that never move, every frame |
| Moving, seen | moving points while visible |
| Moving, hidden short | moving points hidden up to 1 s since last seen |
| Moving, hidden long | moving points hidden longer, the future included |
| Hidden, as SparTrack3D | all hidden point-frames pooled, official formula, to compare with SparTrack3D |

Seen point-frames use the official formula, while hidden and future point-frames use a variation, because the official formula depends on the direction the camera faces, so for a point beside the camera, out of view, the depth falls to zero, so the variation uses the straight-line distance instead.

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
runs/                 — training curves, copied by scripts/nscc.sh logs (found nowhere else)
```

## Machines

The Mac is for editing and git only; a real model on its CPU once crashed it. The laptop, NSCC and other GPUs are in the machines skill.

## Rules

- Invest effort in trying to figure out the issue/the root or main cause, before trying to attempt random fixes and hope it works.
- Cleanliness of the work space is important: code and concepts are unified, so before writing a script, find if one already exists; anything that does the same job is merged, and dead code is deleted without asking. Ask only when a deletion loses data found nowhere else. One-off checks are deleted once their answer is written down; git keeps them.
- No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is.
- Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before recommending something (a model, dataset, prior, speed-up), search properly: the newest strong papers on the task and what they use, their citations, 2026 surveys, then each candidate's paper and code. Then discuss with a rival agent. Never from memory; 2025 work is probably outdated. Say how the search was done and how deeply each source was read.
- docs/design.md is a clean picture of the current design only: an architecture diagram and the spec of each component. It is not a log: no check results, history or reasoning there (results go in results.tsv, old designs stay in git). When the design changes, rewrite the part in place.
- A paper, once read, gets an entry in references/README.md: its key numbers and short quoted snippets with their section or table, so it is read again only for what the entry lacks.
- Designing a new piece of the model, and turning research into ideas for it, is done against a rival: an agent (model "fable") that pushes back, gives a different opinion and tries to beat the idea, kept across the discussion. It may decline a question it finds trivial or unsuitable. Checking a test or code is a bug review, on an agent with the model "fable", not rival work. Reading papers and other manual work go to agents with the model "sonnet", which report the insights.
- No memory files or other new notes files: what should be remembered goes in this file, or in a skill when it is a procedure. 

## How to talk to the user

- Do not lecture the user. No moral commentary, useless disclaimers, or explanations the user did not ask for.
- Short and plain, in ASD-STE100 style: short sentences, one idea each, common words, no term the user hasn't seen explained. Talk like two researcher friends.
- When a background result comes in on a topic the user is not on now, say only that it finished. Bring it up once the current thought is settled, so the train of thought is not broken.
- When it's unclear what the user means, restate their point in one line before answering.
- Put commands, cluster jobs and their polling in background agents, to stay free to talk.
- When the user pushes back, re-check honestly.
