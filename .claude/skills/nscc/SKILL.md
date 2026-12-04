---
name: nscc
description: How to use NSCC, the GPU cluster this project trains on - getting in, the login-node rule, submitting and chaining jobs, walltime and queues, checking jobs, ssh retries, the scratch purge, a second code copy, Hugging Face downloads. Use before any ssh to nscc, qsub, or job check.
---

# Using NSCC

## Getting in

- Needs the NTU VPN (GlobalProtect). NTU's server ends it 4 hours after login, and reconnecting needs the user's 2FA: never try to extend or automate it. ssh then fails with "Connection closed by UNKNOWN port 65535".
- `ssh nscc` works through the `nscc` alias in ~/.ssh/config (made once by scripts/nscc_setup.sh). The jump host is `nscc-jump`.
- scripts/nscc.sh runs one command there (`scripts/nscc.sh 'qstat -u $USER'`), `scripts/nscc.sh pull` pulls the repo, `scripts/nscc.sh logs` copies every run's training curve into runs/. It retries an ssh that fails while the jump host still answers (a blip) and stops with VPN_DOWN when it does not; then tell the user. Never `ssh -O exit` a live connection, never retry a destructive command blindly.

## The login node

Only files, git, qsub/qstat/qdel, ls/grep/tail/tar/scp and light downloads. Never python or anything that computes, not even a quick check: NSCC watches the login node every 5 minutes, and on 17 Nov 2026 it blocked the account and killed its processes after one torch script ran there. Every computation goes in a job. Compute nodes have internet and pip, but no git: clone or pull on the login node, never put git in a job's command.

## Places

- Repo: ~/scratch/genpoint3d. $SCRATCH is unset there: write ~/scratch.
- Python: `module load python/3.11.7-gcc11`, then `source ~/scratch/venvs/fyp/bin/activate`; for a GPU also `module load cuda/12.2.2`.
- The venv has the package installed in editable mode from ~/scratch/genpoint3d. A second copy of the code (to test a change while a run uses the main one) is only used when run as `python -m genpoint3d...` from the copy, or with `PYTHONPATH=$PWD`; a plain `python scripts/x.py` from the copy silently runs the main copy's package. scripts/train.pbs always runs the main copy, so a run of a copy goes through scripts/run.pbs with a CMD that cds into it.

## Jobs

- `qsub -v CMD="python scripts/x.py" scripts/run.pbs`: one command, 4 CPUs, 20 minutes. GPU: add `-l select=1:ncpus=16:ngpus=1:mem=64gb -l walltime=02:00:00`. A new job script starts from scripts/run.pbs, whose header every job copies.
- Every job carries `-q normal -P personal-yhuang01`: `-q ai` rejects personal projects, a job without `-P` is rejected. Inside normal the resources pick the queue: 1 GPU and over 2 h goes to g1 (up to 24 h, one running job per user), up to 4 GPUs and 2 h to gdev (its own limit), CPU only to q1 or qdev.
- Run independent jobs at the same time: a control on gdev beside its test on g1, scoring on gdev while training runs on g1, never chained one after the other.
- Walltime: about twice the expected time, from past logs of the same script. It is a cap, not a reservation, but going past it kills the job. Before submitting a short job, `qstat -Q` to see which queue starts sooner.
- Before the user sleeps or leaves, queue every next step at once with `qsub -W depend=afterok:JOB` (afterany for one that may hit walltime), so the work goes on with the VPN down.
- A job's output is ~/scratch/<job name>.live.log, written as it runs. Make jobs print progress as they go; never hold output back with `| tail` or plain grep (use `grep --line-buffered`).
- `qstat -u $USER` lists jobs, `qstat -f <id>` shows cpu time against wall time, `qdel <id>` stops one, `myprojects` shows the SU left (64 SU a GPU-hour).

## Checking a job

Say before submitting how long it should take and when its first log line is due. Look early (a short job: a few minutes; a long one: about 30 minutes in, when a crash would show), then about every hour until it ends, with ScheduleWakeup rather than only waiting for it. A missed first log line or a job well past its expected time is broken until shown otherwise: find out whether it hangs or is slow (on 14 Nov 2026 a NaN hang cost 8 GPU-hours while it was read as slow).

## Scratch purge

~/scratch deletes files not read for about a month. Python imports from `__pycache__`, so a package's .py sources look unread: on 6 Nov 2026 the venv lost numpy's and pip's .py files and a job died at `import torch` ("module 'numpy' has no attribute 'ndarray'"). If a job dies at import with a missing attribute on a basic package, check that package's files first. Repair with the interpreter's bundled pip:
`python /app/apps/python/3.11.7-gcc11/lib/python3.11/ensurepip/_bundled/pip-23.2.1-py3-none-any.whl/pip install --force-reinstall --no-deps --ignore-installed pip numpy==2.4.6`
Prevent: `find ~/scratch/venvs -type f -exec touch -a {} +` about every three weeks (about 10 minutes on Lustre).

## Setting up from scratch

- DINOv3 is gated: accept its terms on Hugging Face (facebook/dinov3-vits16-pretrain-lvd1689m), make a read token, then `hf auth login` on NSCC.
- `git clone https://github.com/YellowO2/genpoint3d.git` into ~/scratch; make the venv at ~/scratch/venvs/fyp and `pip install -e .` from the repo.
- Hugging Face downloads through its Xet client (`hf download`, `snapshot_download`) hang on NSCC with no error; plain HTTPS to the same `resolve/main/...` URL works (scripts/download_kubric.py).
