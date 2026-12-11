#!/bin/bash
# Step 3 check: ShapeR on the same bodies from Depth Pro 2 depth (true camera and masks), beside seeds 1 and 2 on true depth.
set -euo pipefail
S=$HOME/scratch
CODE=$S/shape_code
TRUE=$S/shaper_out
OUT=$S/shaper_out_dp2
NAMES=$TRUE/names.txt
RUN="python -m genpoint3d.shape.evaluate.shaper.run"
mkdir -p $OUT/run
cp $NAMES $OUT/names.txt

{ for seed in 1 2; do $RUN --seed $seed $TRUE/bodies/*/early.pkl $TRUE/bodies/*/all.pkl; done; } > $S/shaper_seeds.live.log 2>&1 &
seeds=$!

ln -sfn $S/priors/weights/depth-pro-2 $OUT/run/checkpoints
(cd $OUT/run && PYTHONPATH=$CODE $S/venvs/vipe/bin/python $CODE/scripts/adt_depth_pro_2.py --kubric $S/kubric --out $OUT/depth --clips $(cut -c1-6 $NAMES | sort -u))

python -m genpoint3d.shape.evaluate.shaper.prep --kubric $S/kubric --twins $S/movi_objects --gso $S/data/gso --names $NAMES --out $OUT --depth $OUT/depth
python - $TRUE $OUT <<'PY'
import sys
from pathlib import Path
import numpy as np
true, out = map(Path, sys.argv[1:])
for body in sorted((out / "bodies").glob("*/body.npz")):
    a, b = np.load(body), np.load(true / "bodies" / body.parent.name / "body.npz")
    if not all(np.array_equal(a[k], b[k]) for k in ("seen_all", "seen_early", "px")):
        raise ValueError(f"{body.parent.name}: true seen points differ from the shape_shaper_fair run")
print("true seen points equal the shape_shaper_fair run's", flush=True)
PY
$RUN $OUT/bodies/*/early.pkl $OUT/bodies/*/all.pkl
wait $seeds
tail -3 $S/shaper_seeds.live.log
python -m genpoint3d.shape.evaluate.shaper.scores --out $OUT --gso $S/data/gso --names $NAMES
