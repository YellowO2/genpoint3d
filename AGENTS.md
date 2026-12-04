# How we work

## The goal

One model that tracks points in 3D and forecasts them, by keeping the world stored as a game's and playing it with a physics engine. The final-year project ends about May 2027; most of it should be done by Feb 2027, with a paper possible. The design is docs/design.md, the steps docs/todo.md, what cost us time once docs/lessons.md.

## The loop

1. Write the question first: what result would change what we do next, and what we expect.
2. Make one change from the last kept run.
3. Run it. Short checks by default; a long run or a new training setting only on the user's say.
4. Score it with the standard test.
5. Add one row to results.tsv, marked keep or discard. A check that trains nothing gets a row too, test "check", its answer in the verdict. docs/runs.md is the history before results.tsv; nothing new goes there.

A new piece of the design is first trained on one clip, which it should fit almost perfectly, before any real run.

## The standard test

scripts/standard_test.pbs, run by itself at the end of every training job. On 100 val clips of the old Kubric (256 points asked, filled to 1,000) and 10 real TAPVid-3D clips, it gives five headline scores: all points, moving points while hidden, moving points forecast from frame 12, the never-seen side of each body, and all points on the real clips. Each comes with +-, how far luck in which clips were drawn moves it; a gap smaller than that is not a result. It also draws the spinning ball, to look at. The test changes only when we both agree; a change gets a new name in the test column of results.tsv, so rows are compared only under the same test.

## results.tsv

One row per run, tab-separated: date, commit, test, run, step, the five scores with their +-, keep or discard, the question, the verdict. The job prints the scores' part of the row (scripts/results_row.py) and leaves it in the run's folder as row.tsv.

## Where things are

- Code: genpoint3d/. Live scripts: scripts/. One-off checks are deleted once their answer is written down; git keeps them.
- The Mac: editing, git and tiny toy tests only; a real model on its CPU once crashed it.
- Laptop (`ssh omen`, RTX 4060 8 GB, for one-clip checks): the code at ~/genpoint3d, copied from the Mac with rsync; venv ~/venvs/fyp; raw Kubric clips 0-99 at ~/data/kubric. Run python from ~/genpoint3d, not ~.
- NSCC (training): the code at ~/scratch/genpoint3d; each run's checkpoints and scores in its outputs/<run>/, its log at ~/scratch/<run>.live.log. How to get in, submit and check jobs: the nscc skill (.claude/skills/nscc).
- runs/: every run's training curve, copied by `scripts/nscc.sh logs`; it holds data found nowhere else.
- Machines and outside GPU offers for all projects: ~/projects/compute.md.

## Who decides

- The user owns the project and decides its direction. The supervisors' comments are input to weigh, not decisions to wait for.
- Ask the user about ideas and design. Pick parameter values yourself from measurements, and say the value and the reason in one line.
- A newer idea of the user's replaces older written lines: follow it and fix the old line.
- Earlier reasoning (design.md, runs.md verdicts, agent reports) is a hypothesis: check it against the code and data before building on it, and say where you disagree.

## Runs

- Only what can change a decision or an insight: no repeats, sweeps or rescoring for their own sake, and the smallest input that answers (one clip when one clip does).
- The fewest runs: for two add-ons, A and A+B; reuse an earlier run as the reference when its settings match.
- Stop a run that tests an idea once the answer is clear against its reference at the same steps.
- Every check runs the design we are building toward, never with a part of it switched off for convenience.
- Name runs like variables (new_design_reversed), never bare codes.
- Never give "more training steps" as the cause of a gap; look for the design cause.

## Rules

- Measure the exact cause before fixing anything.
- One definition per concept; replaced code is deleted, not kept behind a flag. Before writing a script, find the existing one and how it was last run, and extend it. Cleaning up includes merging anything that does the same job; dead code is deleted without asking. Ask only when a deletion loses data found nowhere else.
- Before adding a rule or threshold, check whether a core idea already covers it; a rule that stays gets a fake-clip test with a known answer.
- No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is.
- Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before recommending anything not ours (a model, dataset, prior, speed-up), search properly: the newest strong papers on the task and what they use, their citations, 2026 surveys, then each candidate's paper and code. Never from memory; 2025 work is probably outdated. Say how the search was done and how deeply each source was read. While designing, read papers for ideas to take, not for how they differ from ours.
- Look at a page or picture yourself (serve it locally, open it in Chrome) before showing it.
- Deferred ideas go in the Later list of docs/design.md, one line each, in the same turn.
- Bug reviews run on agents with the model "fable".
- Commits: add files by name; doc edits ride along with real work, not commits of their own. Never commit docs/weekly_reports/.
- Answers short and plain, the main point first.
