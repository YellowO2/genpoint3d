#!/bin/bash
# Step 3 check: the fine-tuned 3D-Fixer (shape_fixer_full) on the 28 val bodies made from Depth Pro 2 depth (scaled a clip, true camera and masks), told true depth (ratio 0) or estimated depth (ratio 1); step 9000 (the resume files) at ratio 0 is the reference a Depth Pro 2 fine-tune must beat.
set -euo pipefail
S=$HOME/scratch
F=$S/genpoint3d/outputs/shape_fixer_full
O=$S/fixer_dp2_check
python scripts/check_shape_data.py --kubric $S/kubric --twins $S/movi_objects --gso $S/data/gso --split val --clips 1000 --depth $S/shaper_out_dp2/depth --workers 16 --check 8 --out $O/val
run() { python scripts/check_shape_finetune.py evaluate --weights $S/3d_fixer/weights/3D-Fixer --gso $S/data/gso --val $O/val --names $S/fixer_fewer_steps/names28.txt --taught $F/coarse_$1.pt $F/fine_$1.pt --depth-ratio $2 --out $O/$1_ratio$2.json > $O/$1_ratio$2.log 2>&1; }
run step005000 0
run step005000 1
run resume 0
grep -h "bodies .*empty" $O/*.log
