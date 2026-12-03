# Using NSCC (the GPU cluster)

## Getting in

- Needs the NTU VPN; it ends about 4 hours after login, and ssh then fails with "Connection closed by UNKNOWN port 65535".
- `ssh nscc` works through the `nscc` alias in ~/.ssh/config (made once by scripts/nscc_setup.sh).
- scripts/nscc.sh runs one command there: `scripts/nscc.sh 'qstat -u $USER'`.

## Rules

- The login node is only for files, git, qsub/qstat/qdel, ls/grep/tail/tar/scp. Never python there (the account was blocked for it once). Anything that computes goes in a job.
- Compute nodes have internet and pip, but no git: clone or pull on the login node.
- ~/scratch deletes files not read for a month.

## Setting up from scratch

- DINOv3 is gated: accept its terms on Hugging Face (facebook/dinov3-vits16-pretrain-lvd1689m), make a read token, then `hf auth login` on NSCC.
- `git clone https://github.com/YellowO2/genpoint3d.git` into ~/scratch; make the venv at ~/scratch/venvs/fyp and `pip install -e .` from the repo.
- $SCRATCH is unset there: write ~/scratch.

## Places

- Repo: ~/scratch/genpoint3d
- Python: `module load python/3.11.7-gcc11`, then `source ~/scratch/venvs/fyp/bin/activate`; for a GPU also `module load cuda/12.2.2`
- The venv imports the package from ~/scratch/genpoint3d; another copy of the code needs `python -m ...` from its folder, or `PYTHONPATH=$PWD`.

## Jobs

- `qsub -v CMD="python scripts/x.py" scripts/run.pbs`: one command, 4 CPUs, 20 minutes.
- GPU: add `-l select=1:ncpus=16:ngpus=1:mem=64gb -l walltime=02:00:00`.
- `qstat -u $USER` lists jobs, `qdel <id>` stops one, `qstat -Q` shows how busy each queue is.
- A job's output: ~/scratch/<job name>.live.log, written as it runs.
- Every job script carries `-q normal -P personal-yhuang01`: `-q ai` rejects personal projects, and a job without `-P` is rejected. Inside normal, the resources asked pick the queue: 1 GPU and over 2 h goes to g1 (up to 24 h), up to 4 GPUs and 2 h to gdev, CPU only to q1 or qdev.
- Walltime is a cap, not a reservation, but going past it kills the job.
- `myprojects` shows the SU left.
- A new job script starts from scripts/run.pbs, which every job's header copies.
