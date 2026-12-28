import re
import subprocess

BACK, LEAST_GAIN, HOSTS = 5000, 0.01, ("nscc", "nscc2")
READ = r"for f in $(ls -d ~/scratch/outputs/*/train.log ~/scratch/outputs/*/real/train.log 2>/dev/null); do [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 3600 ] || continue; echo RUN $f; grep -oE '^step [0-9]+ held out over_half [0-9.]+ overlap_each [0-9.]+' $f; done; true"


def scores_of(log):
    return {int(step): (float(half), float(each)) for step, half, each in re.findall(r"step (\d+) held out over_half ([\d.]+) overlap_each ([\d.]+)", log)}


def verdict(scores):
    last = max(scores)
    before = [v for step, v in scores.items() if step <= last - BACK]
    if len(before) < 2:
        return "too early to say"
    since = [v for step, v in scores.items() if step > last - BACK]
    gains = [max(new) - max(old) for new, old in zip(zip(*since), zip(*before))]
    told = f"over {BACK} steps to {last}, unseen: more than half right {gains[0]:+.3f}, overlap {gains[1]:+.3f}"
    return ("STOP IT, flat " if max(gains) < LEAST_GAIN else "still gaining ") + told


if __name__ == "__main__":
    for host in HOSTS:
        logs = subprocess.run(["ssh", "-o", "BatchMode=yes", host, READ], check=True, capture_output=True, text=True).stdout
        for run in logs.split("RUN ")[1:]:
            name, _, log = run.partition("\n")
            scores = scores_of(log)
            print(host, name, verdict(scores) if scores else "no scores in its log")
