# How we work

## The goal

One model that tracks points in 3D and forecasts them, by keeping the world stored as a game's and playing it with a physics engine. The design is docs/design.md, the steps docs/todo.md, what cost us time once docs/lessons.md.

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
- Laptop (`ssh omen`, RTX 4060 8 GB, for one-clip checks): the code at ~/genpoint3d, copied from the Mac with rsync; venv ~/venvs/fyp; raw Kubric clips 0-99 at ~/data/kubric. Run python from ~/genpoint3d, not ~.
- NSCC: the code at ~/scratch/genpoint3d; each run's checkpoints and scores in its outputs/<run>/, its log at ~/scratch/<run>.live.log. How to get in and submit jobs: docs/nscc.md.

## Rules

- NSCC login node: files, git and qsub only, never python. Compute nodes have no git.
- After queuing a job, check it early (about 30 min in), then every hour.
- Measure the exact cause before fixing anything.
- One definition per concept; replaced code is deleted, not kept behind a flag.
- No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is.
- Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Commits are the user's alone: no co-author lines. Add files by name. Never commit docs/weekly_reports/.
- Answers short and plain, the main point first.
