#!/bin/bash
# Step 3 check: install TRELLIS.2, make every body's mesh at each setting on one GPU, then score them on the CPUs; run from the shape code copy with a CUDA module loaded.
set -euo pipefail
S=$HOME/scratch
O=$S/trellis2_out
HERE=$(dirname $0)
mkdir -p $O
bash $HERE/install.sh
source $S/venvs/trellis2/bin/activate
export PYTHONPATH=$PWD:$S/trellis2_src/TRELLIS.2 ATTN_BACKEND=xformers PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
RUN="python -m genpoint3d.shape.evaluate.trellis2.run --val $S/shape_data/val_view --names $S/fixer_fewer_steps/names28.txt --out $O"
$RUN generate --weights $S/trellis2_src/weights
$RUN score --gso $S/data/gso --px $S/shaper_out/scores.json
echo "=== TRELLIS2 DONE ==="
