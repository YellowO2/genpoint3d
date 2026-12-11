#!/bin/bash
# Step 3 check: shape_fixer_full's kept stages and the smoke's, scored on the same 30 bodies at once on one GPU, from the frozen code copy (CODE).
set -euo pipefail
S=$HOME/scratch
F=$S/genpoint3d/outputs/shape_fixer_full
SCORES=$S/shape_fixer_full_scores
mkdir -p $SCORES
pids=()
for pair in step005000:$F/coarse_step005000.pt:$F/fine_step005000.pt step009000:$F/coarse_resume.pt:$F/fine_resume.pt \
            smoke000300:$S/shape_data/smoke/coarse_step000300.pt:$S/shape_data/smoke/fine_step000300.pt; do
  IFS=: read label coarse fine <<< "$pair"
  python scripts/check_shape_finetune.py evaluate --weights $S/3d_fixer/weights/3D-Fixer --gso $S/data/gso --val $S/shape_data/val \
    --names $S/a4d_out/names.txt --taught $coarse $fine --out $SCORES/$label.json > $SCORES/$label.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
grep -h "bodies .*empty" $SCORES/*.log
