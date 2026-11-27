"""A run's standard scores as its row of results.tsv: the columns from `run` to `real_pm`, from the
JSON files scripts/standard_test.pbs wrote into the run's folder. A score not taken is left empty.

  python scripts/results_row.py outputs/RUN
"""

import json
import sys
from pathlib import Path

# (column, file, key): each headline score, then its spread.
COLUMNS = (("all", "standard_c0", "average_pts_within_thresh"),
           ("moving_hidden", "standard_c0", "apd_moving_hidden"),
           ("forecast_moving", "standard_c12", "apd_moving_fut"),
           ("shape_back", "standard_c0", "shape_back"),
           ("real", "standard_real", "average_pts_within_thresh"))


def row(run: Path) -> list[str]:
    scores = {f.stem: json.loads(f.read_text()) for f in run.glob("standard_*.json")}
    out = [run.name, str(next((s["step"] for s in scores.values()), ""))]
    for _, file, key in COLUMNS:
        s = scores.get(file, {})
        out += [f"{s[key]:.3f}" if key in s else "", f"{s[f'{key}_pm']:.3f}" if f"{key}_pm" in s else ""]
    return out


if __name__ == "__main__":
    print("\t".join(row(Path(sys.argv[1]))))
