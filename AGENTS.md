# How we work

## The goal

The user is a researcher at NTU Singapore working on state-of-the-art 4D reconstruction and world models. The goal is to make a breakthrough model that tracks/reconstructs points in 3D and forecasts them, by keeping the world stored as a game's and playing it with a physics engine. Think of it as a real world to physics engine converter, which unifies the task of point tracking and forecasting. The research project ends about May 2027; most of it should be done by Jan 2027. The design is docs/design.md, what cost us time once docs/lessons.md.

## The loop

We follow the following loop when implementing to make sure our work is clean.
1. Write the question first: what result would change what we do next, and what we expect.
2. Make one change from the last kept run.
3. Run it. Short checks by default; a long run or a new training setting only on the user's say.
4. Score it with the standard test (scripts/standard_test.pbs, run by itself at the end of every training job). A gap smaller than a score's +- is not a result.
5. Add one row to results.tsv, marked keep or discard. A check that trains nothing gets a row too, test "check", its answer in the verdict. docs/runs.md is the history before results.tsv; nothing new goes there.

For a basic design check, the new piece of the design can be first trained on 1 clip, which it should fit almost perfectly, before any real run.

## Where things are

- Code: genpoint3d/. Live scripts: scripts/. One-off checks are deleted once their answer is written down; git keeps them.
- The Mac: editing, git and tiny toy tests only; a real model on its CPU once crashed it.
- Laptop (`ssh omen`, RTX 4060 8 GB, for one-clip checks): the code at ~/genpoint3d, copied from the Mac with rsync; venv ~/venvs/fyp; raw Kubric clips 0-99 at ~/data/kubric. Run python from ~/genpoint3d, not ~.
- NSCC (training): the code at ~/scratch/genpoint3d; each run's checkpoints and scores in its outputs/<run>/, its log at ~/scratch/<run>.live.log. How to get in, submit and check jobs: the nscc skill (.claude/skills/nscc).
- runs/: every run's training curve, copied by `scripts/nscc.sh logs`; it holds data found nowhere else.
- Machines and outside GPU offers for all projects: ~/projects/compute.md.

## Runs
- Speed is extremely important. Before running or iterating, think of how the runs/training can be optimised, or quicker ways to test the hypothesis so as to iterate fast.   
- Highest value first. Do not waste time testing a hypothesis that likely does not improve the model. Only what can change a decision or an insight: no repeats, sweeps or rescoring for their own sake, and the smallest input that answers (one clip when one clip does).
- The fewest runs: for two add-ons, A and A+B; reuse an earlier run as the reference when its settings match.
- Stop a run that tests an idea once the answer is clear against its reference at the same steps.
- We want the the runs name to be direct and easy to tell what it is, hence, name a run as a short clear sentence of what changed, e.g. (engine_uses_bars, depth_from_depthpro2);
- Never give "more training steps" as the cause of a gap; look for the design cause.
As since, the intution for all the above points are all to allow faster testing and narrowing of solution space.

## Rules

- Invest effort in trying to figure out the issue/the cause before trying to attempt random fixes and hope it works.
- Cleanliness of work space is important. We do not want to keep redundent code/functions or scripts in code base. Code and concepts should be unified. Before writing a script, find if one already exists so no redundency is created. Cleaning up includes merging anything that does the same job; dead code is deleted without asking. Ask only when a deletion loses data found nowhere else.
- No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is.
- Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before recommending anything not ours (a model, dataset, prior, speed-up), search properly: the newest strong papers on the task and what they use, their citations, 2026 surveys, then each candidate's paper and code. Never from memory; 2025 work is probably outdated. Say how the search was done and how deeply each source was read.
- Deferred ideas go in the Later list of docs/design.md, one line each, in the same turn.
- Bug reviews run on agents with the model "fable".
- No memory files or other new notes files: what should be remembered goes in this file, or in a skill when it is a procedure. 

## How we talk

- No lecturing unless it impacts the success of creating a breakthrough model. 
- Short and plain, in ASD-STE100 style: short sentences, one idea each, common words, no term the user hasn't seen explained. Talk like two researcher friends.
- Lead with the one main point, then the logic, then at most one question. Never a bare list of points, never several new things at once.
- When it's unclear what the user means, restate their point in one line before answering.
- The user explains a concept in their own words; correct it one short line at a time. In their writing, tighten their text only; flag a wrong claim in one line outside it.
- Never the AskUserQuestion pop-up (it blocks voice); ask in chat, numbered.
- Put commands, cluster jobs and their polling in background agents, to stay free to talk.
- When the user pushes back, re-check honestly.
