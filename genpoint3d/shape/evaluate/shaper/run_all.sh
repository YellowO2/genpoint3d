#!/bin/bash
# Step 3 check: ShapeR on the install's own sample (ADT stool), then on every prepared body.
set -euo pipefail
OUT=$HOME/scratch/shaper_out
mkdir -p $OUT/smoke
[ -f $OUT/smoke/ADT1292__stool.pkl ] || cp ${SHAPER_SRC:-$HOME/scratch/shaper_src_ok}/weights/ADT1292__stool.pkl $OUT/smoke/
RUN="python -m genpoint3d.shape.evaluate.shaper.run"
$RUN $OUT/smoke/ADT1292__stool.pkl
$RUN $OUT/bodies/*/early.pkl $OUT/bodies/*/all.pkl
