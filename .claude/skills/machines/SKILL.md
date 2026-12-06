---
name: machines
description: Where to run things - the laptop (ssh omen: venvs, data, worker limit) for one-clip checks, and NSCC, the GPU cluster this project trains on (getting in, the login-node rule, submitting and chaining jobs, walltime and queues, checking jobs, ssh retries, the scratch purge, a second code copy, Hugging Face downloads). Use before any ssh to omen or nscc, qsub, or job check.
---

# Machines

Other GPUs are listed in ~/projects/compute.md.

## The laptop

`ssh omen`, RTX 4060 8 GB, 15 GB RAM: one-clip checks. Code at ~/genpoint3d, synced from the Mac with rsync; run python from there. Venvs: fyp (ours), tapip3d (TAPIP3D; knn swapped for torch, no nvcc), aria (makes the ADT clips), kubric (renders Kubric). Data in ~/data: kubric, kubric_real, kubric_test_present, adt, adt_tapip3d, gso, true_world. At most 5 PyBullet workers (2.2 GB each).

A backgrounded heredoc (`nohup python - > log 2>&1 <<'PY' &`) exits at once, as `&` gives it /dev/null for stdin: write the script to a file, then `nohup python file.py &`.

## NSCC

### Getting in

- Needs the NTU VPN (GlobalProtect). NTU's server ends it 4 hours after login, and reconnecting needs the user's 2FA: never try to extend or automate it. ssh then fails with "Connection closed by UNKNOWN port 65535".
- `ssh nscc` works through the `nscc` alias in ~/.ssh/config (made once by scripts/nscc_setup.sh). The jump host is `nscc-jump`.
- scripts/nscc.sh runs one command there (`scripts/nscc.sh 'qstat -u $USER'`), `scripts/nscc.sh pull` pulls the repo, `scripts/nscc.sh logs` copies every run's training curve into runs/. It retries an ssh that fails while the jump host still answers (a blip) and stops with VPN_DOWN when it does not; then tell the user. Never `ssh -O exit` a live connection, which would end the login the user typed codes for; never retry a destructive command blindly.
- ~/.ssh/config multiplexes nscc (ControlPersist 10m). When the VPN drops, the socket outlives the tunnel and the next command fails with `mux_client_request_session: read from master failed: Broken pipe`. Only then clear it with `ssh -O exit nscc` and reconnect. A PBS job needs no connection and is unaffected.

### The login node

Only files, git, qsub/qstat/qdel, ls/grep/tail/tar/scp and light downloads. Never python or anything that computes, not even a quick check: NSCC watches the login node every 5 minutes, and on 17 Nov 2026 it blocked the account and killed its processes after one torch script ran there. Every computation goes in a job. Compute nodes have internet and pip, but no git: clone or pull on the login node, never put git in a job's command.

### Places

- Repo: ~/scratch/genpoint3d; each run's checkpoints and scores in outputs/<run>/ there. $SCRATCH is unset there: write ~/scratch. Disk is never the limit: 100 TB and 200M files (`lfs quota -h -u $USER /scratch`); all 11,000 raw Kubric clips are about 143 GB (13 MB, 49 files a clip; 7.3 MB cached).
- Python: `module load python/3.11.7-gcc11`, then `source ~/scratch/venvs/fyp/bin/activate`; for a GPU also `module load cuda/12.2.2`.
- The venv has the package installed in editable mode from ~/scratch/genpoint3d. A second copy of the code (to test a change while a run uses the main one) is only used when run as `python -m genpoint3d...` from the copy, or with `PYTHONPATH=$PWD`; a plain `python scripts/x.py` from the copy silently runs the main copy's package. scripts/train.pbs always runs the main copy, so a run of a copy goes through scripts/run.pbs with a CMD that cds into it.

### Jobs

- `qsub -v CMD="python scripts/x.py" scripts/run.pbs`: one command, 4 CPUs, 20 minutes. GPU: add `-l select=1:ncpus=16:ngpus=1:mem=64gb -l walltime=02:00:00`. A new job script starts from scripts/run.pbs, whose header every job copies.
- Every job carries `-q normal -P personal-yhuang01`: `-q ai` rejects personal projects, a job without `-P` is rejected. Inside normal the resources pick the queue: 1 GPU and over 2 h goes to g1 (up to 24 h, one running job per user), up to 4 GPUs and 2 h to gdev (its own limit), CPU only to q1 or qdev.
- Run independent jobs at the same time: a control on gdev beside its test on g1, scoring on gdev while training runs on g1, never chained one after the other.
- Walltime: about twice the expected time, from past logs of the same script. It is a cap, not a reservation, but going past it kills the job. Before submitting a short job, `qstat -Q` to see which queue starts sooner.
- Before the user sleeps or leaves, queue every next step at once with `qsub -W depend=afterok:JOB` (afterany for one that may hit walltime), so the work goes on with the VPN down.
- A job's output is ~/scratch/<job name>.live.log, written as it runs. Make jobs print progress as they go; never hold output back with `| tail` or plain grep (use `grep --line-buffered`).
- `qstat -u $USER` lists jobs, `qstat -f <id>` shows cpu time against wall time, `qdel <id>` stops one, `myprojects` shows the SU left (64 SU a GPU-hour).

### Checking a job

Say before submitting how long it should take and when its first log line is due. Look early (a short job: a few minutes; a long one: about 30 minutes in, when a crash would show), then about every hour until it ends, with ScheduleWakeup rather than only waiting for it. A missed first log line or a job well past its expected time is broken until shown otherwise: find out whether it hangs or is slow (on 14 Nov 2026 a NaN hang cost 8 GPU-hours while it was read as slow). For a slow job, compare cpu time with wall time first (`qstat -f <id> | grep resources_used`): preprocessing once ran 46 s a clip with 28 min of CPU in 4 h 49 min, waiting on Lustre reading 48 small files one after another; threaded reads (KUBRIC_READ_WORKERS) made it 3.7 s. Waiting and slow compute need opposite fixes.

### Scratch purge

~/scratch deletes files not read for about a month. Python imports from `__pycache__`, so a package's .py sources look unread: on 6 Nov 2026 the venv lost numpy's and pip's .py files and a job died at `import torch` ("module 'numpy' has no attribute 'ndarray'"). If a job dies at import with a missing attribute on a basic package, check that package's files first. Repair with the interpreter's bundled pip:
`python /app/apps/python/3.11.7-gcc11/lib/python3.11/ensurepip/_bundled/pip-23.2.1-py3-none-any.whl/pip install --force-reinstall --no-deps --ignore-installed pip numpy==2.4.6`
Prevent: `find ~/scratch/venvs -type f -exec touch -a {} +` about every three weeks (about 10 minutes on Lustre).

### Setting up from scratch

- DINOv3 is gated: accept its terms on Hugging Face (facebook/dinov3-vits16-pretrain-lvd1689m), make a read token, then `hf auth login` on NSCC.
- `git clone https://github.com/YellowO2/genpoint3d.git` into ~/scratch; make the venv at ~/scratch/venvs/fyp and `pip install -e .` from the repo.

## Downloads

- Hugging Face's Xet client (`hf download`, `snapshot_download`) hangs on NSCC with no error and no files; plain HTTPS to the same `resolve/main/...` URL works (scripts/download_kubric.py, resumes). Small gated weights (DINOv3) come down fine with `hf download`. Check in 5 seconds: `curl -sIL -m 30 "https://huggingface.co/datasets/zbww/tapip3d-kubric/resolve/main/000000/000000.npy" | grep -E "^HTTP|^location"`. The login node fetches 6 to 10 files a second (3,500 Kubric clips about 8 h).
- Never pass hundreds of allow_patterns: every file is matched against every pattern, and 500 patterns x 25,000 files looks exactly like a hang. Use one pattern with a character class, e.g. `"000[0-4]*/*"`.
- `hf` on the PATH can come from ~/.local/bin while the venv has no huggingface_hub: check with `python -c "import huggingface_hub"`.
- A listing that stops at a round number may be cut: the HF tree API listed 1,000 Kubric folders, but clips go up to 010999. Probe past it.
- ADT: aria_dataset_downloader does not retry, and some files break at the same byte on every rerun. Byte-range requests to the same link work: ~/data/adt/fetch_by_range.py on the laptop (32 MB pieces, retries, the json's sha1). TAPVid-3D's generator drops ADT's camera path (extrinsics_w2c) though its README says the clips carry it; Google's query files have it. The Lite recordings end in _61283, not _M1292.
