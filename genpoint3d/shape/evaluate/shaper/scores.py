"""Step 3 check: ShapeR's meshes (every seed run) and the hull of the same input points, scored against the true mesh, never-seen side first; 4DAnything's and 3D-Fixer's scores beside them."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from genpoint3d.shape.evaluate.hull import hull
from genpoint3d.shape.evaluate.score import UNSEEN_SHARE, score, surface
from genpoint3d.shape.evaluate.shaper.prep import EVIDENCE
from genpoint3d.shape.tools.true_mesh import true_mesh

SMALL_PX = (20, 60)
KEYS = ("unseen_chamfer_share", "unseen_covered", "chamfer_share", "iou")
GROUPS = (("all", lambda px: True), ("20-60 px", lambda px: SMALL_PX[0] <= px <= SMALL_PX[1]), ("over 60 px", lambda px: px > SMALL_PX[1]))


def body_frame(points, saved):
    return (points + saved["centre"]) @ saved["turn"]


def seeds(folder, evidence):
    return sorted(int(re.search(r"_s(\d+)\.npz$", f.name).group(1)) for f in folder.glob(f"{evidence}_shaper_s*.npz"))


def score_body(folder, gso, earlier, fixers):
    body = np.load(folder / "body.npz")
    size = float(body["size"])
    true = surface(*true_mesh(str(body["asset"]), size, gso))
    row = {"body": folder.name, "px": float(body["px"]), "size": size}
    row.update({k: earlier[k] for k in ("a4d_icp", "fixer") if k in earlier})
    if "hull" in earlier:
        row["hull_a4d_test"] = earlier["hull"]
    for label, scores in fixers.items():
        if folder.name in scores and not scores[folder.name]["empty"]:
            row[label] = {k: scores[folder.name][k] for k in KEYS}
    seen = {evidence: body[f"seen_{evidence}"] for evidence in EVIDENCE}
    for evidence, points in seen.items():
        row[f"never_seen_share_{evidence}"] = float((cKDTree(points).query(true)[0] > UNSEEN_SHARE * size).mean())
    for evidence in EVIDENCE:
        saved = np.load(folder / f"{evidence}.npz")
        row[f"hull_{evidence}"] = score(surface(*hull(body_frame(saved["points"], saved))), true, seen[evidence], size).__dict__
        for seed in seeds(folder, evidence):
            made = np.load(folder / f"{evidence}_shaper_s{seed}.npz")
            key = f"shaper_{evidence}_s{seed}"
            row[key] = score(surface(body_frame(made["vertices"], saved), made["faces"]), true, seen[evidence], size).__dict__
            row[key].update({k: v for k, v in json.loads((folder / f"{evidence}_shaper_s{seed}.json").read_text()).items() if k in ("seconds", "peak_gb", "views")})
    return row


def methods(rows):
    present = {k for r in rows for k, v in r.items() if isinstance(v, dict)}
    shaper = lambda e: sorted(k for k in present if k.startswith(f"shaper_{e}_s"))
    order = shaper("early") + ["hull_early"] + shaper("all") + ["hull_all", "hull_a4d_test", "a4d_icp", "fixer"]
    return [m for m in order if m in present] + sorted(present - set(order))


def table(rows):
    lines = []
    for label, keep in GROUPS:
        group = [r for r in rows if keep(r["px"])]
        if not group:
            continue
        shares = " / ".join(f"{np.mean([r[f'never_seen_share_{e}'] for r in group]):.2f}" for e in EVIDENCE)
        lines.append(f"\n{label}, {len(group)} bodies, never-seen share of the true surface early / all {shares} | unseen chamfer share | unseen covered | whole chamfer share | IoU | beats hull on unseen chamfer")
        for method in methods(group):
            have = [r for r in group if method in r and not np.isnan(r[method]["unseen_chamfer_share"])]
            if not have:
                continue
            means = " | ".join(f"{np.mean([r[method][k] for r in have]):.4f}" for k in KEYS)
            wins = ""
            if method.startswith("shaper_"):
                hull_key = "hull_" + method.split("_")[1]
                wins = f" | {sum(r[method]['unseen_chamfer_share'] < r[hull_key]['unseen_chamfer_share'] for r in have)}/{len(have)}"
            lines.append(f"{method} (n={len(have)}) | {means}{wins}")
        for evidence in EVIDENCE:
            runs = sorted(k for k in methods(group) if k.startswith(f"shaper_{evidence}_s"))
            paired = [r for r in group if all(k in r for k in runs)]
            if len(runs) < 2:
                continue
            per_seed = np.array([[np.mean([r[k][key] for r in paired]) for key in KEYS] for k in runs])
            spread = " | ".join(f"{m:.4f} +- {s:.4f}" for m, s in zip(per_seed.mean(0), per_seed.std(0, ddof=1)))
            lines.append(f"shaper_{evidence} mean of {len(runs)} seeds +- seed std (n={len(paired)}) | {spread}")
    timed = [r[k] for r in rows for k in r if k.startswith("shaper_")]
    lines.append(f"\nShapeR per body: median {np.median([t['seconds'] for t in timed]):.1f} s, max {np.max([t['seconds'] for t in timed]):.1f} s, peak GPU memory {np.max([t['peak_gb'] for t in timed]):.1f} GB")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gso", required=True)
    p.add_argument("--earlier", type=Path, help="the 4DAnything test's scores.json, same bodies")
    p.add_argument("--fixer", nargs="*", default=[], type=Path, help="check_shape_finetune.py evaluate scores on the same bodies, each shown as fixer_<file stem>")
    p.add_argument("--names", type=Path, required=True)
    args = p.parse_args()
    earlier = {r["body"]: r for r in json.loads(args.earlier.read_text())} if args.earlier else {}
    fixers = {f"fixer_{path.stem}": {r["body"]: r for r in json.loads(path.read_text())} for path in args.fixer}
    rows = []
    for name in args.names.read_text().split():
        if not (args.out / "bodies" / name / "early_shaper_s0.npz").exists():
            print(f"{name}: no ShapeR result, left out", flush=True)
            continue
        rows.append(score_body(args.out / "bodies" / name, args.gso, earlier.get(name, {}), fixers))
        print(json.dumps(rows[-1]), flush=True)
    (args.out / "scores.json").write_text(json.dumps(rows, indent=1))
    summary = table(rows)
    (args.out / "summary.txt").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
