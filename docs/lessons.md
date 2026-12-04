# Lessons

Things that cost real time, written down so they only cost it once. How NSCC works is in the nscc skill (.claude/skills/nscc).

## Downloading the Kubric dataset: huggingface_hub hangs on NSCC

`hf download` and `snapshot_download` run forever with no error and no files. Hugging Face serves file data through Xet (`us.aws.cdn.hf.co/xet-bridge-us/...`), and the `hf_xet` client doesn't get through on NSCC; plain HTTPS to the same redirect does. Use scripts/download_kubric.py (plain urllib, resumes). Small gated model weights (DINOv3) download fine with `hf download`; the problem is the dataset's Xet files.

Check in 5 seconds:

```bash
curl -sIL -m 30 "https://huggingface.co/datasets/zbww/tapip3d-kubric/resolve/main/000000/000000.npy" | grep -E "^HTTP|^location"
```

## The dataset has 11,000 clips, not 1,000

The HF tree API lists exactly 1,000 folders, ending at 000999. Sequences exist up to 010999. Don't trust a listing that stops at a round number; probe past it.

## Never pass hundreds of allow_patterns

huggingface_hub matches every file against every pattern: 500 patterns x 25,000 files looks exactly like a hang. Use one pattern with a character class, e.g. `"000[0-4]*/*"`.

## `hf` on the PATH doesn't mean huggingface_hub is in the venv

The CLI can come from ~/.local/bin while the venv has no huggingface_hub. Check with `python -c "import huggingface_hub"`, not `hf auth whoami`.

## Backgrounding a heredoc doesn't work

`nohup python - > log 2>&1 <<'PY' &` exits at once: `&` gives stdin /dev/null. Write the script to a file, then `nohup python file.py &`.

## Never feed all-zero tokens through a multiplicative norm

AdaRMSNorm (genpoint3d/train/model/layers.py) only scales, and rms_norm(0) is 0, so zero tokens stay zero through the whole network, no gradient flows, and the loss sits still with no error. It cost 400 steps once.

## A slow job: compare cput with walltime first

Preprocessing once ran at 46 s a clip against 4 s before. `qstat -f <jobid> | grep resources_used` showed 28 min of CPU in 4 h 49 min: the job was waiting, not computing. /scratch is Lustre, and each clip's 48 small files were read one after another. Threaded reads (KubricSequenceDataset.py, KUBRIC_READ_WORKERS) made it 3.7 s a clip. Idle time and slow compute need opposite fixes, so measure which it is before optimising.

## Two caches of the same clips hold different query points

The prepare step picks the points to track at random (unseeded), so scores from two caches aren't directly comparable. Compare runs on the same cache.

## A stale ssh socket after the VPN drops

~/.ssh/config multiplexes nscc (ControlPersist 10m). When the VPN drops, the socket outlives the tunnel and the next command fails with `mux_client_request_session: read from master failed: Broken pipe`. Only then clear it with `ssh -O exit nscc` and reconnect; never on a live connection, which would end the login the user typed codes for. A PBS job needs no connection and is unaffected.

## Sizes and speeds

Disk is never the limit: the scratch quota is 100 TB and 200M files (lfs quota -h -u $USER /scratch), and all 11,000 raw clips are about 143 GB.

| what | measured |
| --- | --- |
| download, NSCC login node | 6 to 10 files a second; 3,500 clips (171k files) about 8 h |
| raw Kubric clip | 13 MB, 49 files |
| preprocess, 16 threaded reads, A100 node | 3.7 s a clip |
| cached clip | 7.3 MB |
