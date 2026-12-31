import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

saved = np.load(Path.home() / f"outputs/front_back/{sys.argv[1]}.npz", allow_pickle=True)
d, rows = saved["doubts"].copy(), saved["rows"]
d[3:5] /= np.array([r[3] for r in rows], float)[d[6].astype(int)]
for k, name in enumerate(("front", "back")):
    unsure, wrong, thing = d[k], d[3 + k], d[6]
    order = np.argsort(unsure)
    print(name, "error from the surest fifth to the least sure:", *[f"{wrong[p].mean():.3f}" for p in np.array_split(order, 5)], "| rank match", round(spearmanr(unsure, wrong)[0], 2), "| inside one thing", round(np.nanmean([spearmanr(unsure[thing == t], wrong[thing == t])[0] for t in np.unique(thing)]), 2))
first = np.array([[d[2][d[6] == t].mean(), d[5][d[6] == t][0]] for t in np.unique(d[6])])
print("place", *[f"{np.median(first[p, 1]):.3f}" for p in np.array_split(np.argsort(first[:, 0]), 5)], "| rank match", round(spearmanr(*first.T)[0], 2))
