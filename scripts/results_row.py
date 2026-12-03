"""A run's standard scores as its row of results.tsv: the columns from `run` to `real_pm`, from the
JSON files scripts/standard_test.pbs wrote into the run's folder. A score not taken is left empty.

  python scripts/results_row.py outputs/RUN
"""

import json
import sys
from pathlib import Path

from genpoint3d.train.score.Tally import HEADLINE

COLUMNS = [("standard_c12" if key == "apd_moving_fut" else "standard_c0", key) for key in HEADLINE] + [("standard_real", HEADLINE[0])]


def row(run: Path) -> list[str]:
    scores = {f.stem: json.loads(f.read_text()) for f in run.glob("standard_*.json")}
    out = [run.name, str(next((s["step"] for s in scores.values()), ""))]
    for file, key in COLUMNS:
        s = scores.get(file, {})
        out += [f"{s[key]:.3f}" if key in s else "", f"{s[f'{key}_pm']:.3f}" if f"{key}_pm" in s else ""]
    return out


if __name__ == "__main__":
    print("\t".join(row(Path(sys.argv[1]))))
