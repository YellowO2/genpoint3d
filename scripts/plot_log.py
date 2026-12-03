"""
Plot training runs' logs (outputs/RUN/log.json, runs/*.json) on shared axes:
APD beside each run's static baseline (dashed; dotted, runs/static_baseline.json
when given), and train (solid) and val (dashed) loss. Runs are labelled by
position: run 1 is the first file given.

Run:  python scripts/plot_log.py outputs/RUN/log.json
      python scripts/plot_log.py runs/*.json --out runs/compare.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None, help="default: beside the first log")
    args = p.parse_args()

    logs = [f for f in args.logs if f.name != "static_baseline.json"]
    baselines = [json.loads(f.read_text())["average_pts_within_thresh"] for f in args.logs if f.name == "static_baseline.json"]
    runs = [(f"run {i}", f, json.loads(f.read_text())) for i, f in enumerate(logs, 1)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colours = plt.cm.viridis([i / max(len(runs) - 1, 1) * 0.75 for i in range(len(runs))])
    for (name, _, entries), c in zip(runs, colours):
        for a, key, style, label in ((ax[0], "average_pts_within_thresh", "-", name),
                                     (ax[0], "apd_static", "--", f"{name} static"),
                                     (ax[1], "train_loss", "-", f"{name} train"),
                                     (ax[1], "val_loss", "--", f"{name} val")):
            had = [e for e in entries if key in e]
            if had:
                a.plot([e["step"] for e in had], [e[key] for e in had], ls=style, color=c, marker="o", ms=2, label=label)
    for b in baselines:
        ax[0].axhline(b, ls=":", c="grey", lw=1.2, label="static baseline")
    ax[0].set_ylabel("APD")
    ax[0].set_ylim(0, 1)
    ax[1].set_ylabel("loss")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("step")
        a.grid(alpha=.3)
        a.legend(fontsize=8)

    out = args.out or logs[0].with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    for name, f, entries in runs:
        scored = [e for e in entries if "average_pts_within_thresh" in e]
        if scored:
            best = max(scored, key=lambda e: e["average_pts_within_thresh"])
            print(f"  {name}  {f.stem:22} best APD {best['average_pts_within_thresh']:.4f} at step {best['step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
