#!/bin/bash
# Step 3 check: imagined meshes (evaluate.imagined) for the named look_kubric clips that have none, the clips split over the job's GPUs; run inside a GPU job with cuda loaded.
# Alone: qsub -N imagined50 -l select=1:ncpus=32:ngpus=4:mem=128gb -l walltime=01:00:00 -v CMD="module load cuda/12.2.2; bash genpoint3d/shape/evaluate/imagined.sh CLIPS" scripts/run.pbs
set -euo pipefail
R=$HOME/scratch
CODE=${CODE:-$R/genpoint3d}
MADE=$R/genpoint3d/outputs/imagined_meshes
F=$R/genpoint3d/outputs/shape_fixer_full
MISSING=$(for c in "$@"; do [ -f $MADE/$c.npz ] || echo $c; done | sort -u)
[ -z "$MISSING" ] && { echo "imagined meshes: all $# clips made"; exit 0; }
IFS=, read -ra GPU <<< "${CUDA_VISIBLE_DEVICES:-0}"
echo "imagined meshes: $(echo $MISSING | wc -w) clips to make on ${#GPU[@]} GPUs"
source $R/venvs/fixer/bin/activate
pids=()
for g in "${!GPU[@]}"; do
  PART=$(echo "$MISSING" | awk -v g=$g -v n=${#GPU[@]} '(NR - 1) % n == g')
  [ -z "$PART" ] && continue
  CUDA_VISIBLE_DEVICES=${GPU[$g]} TORCH_HOME=$R/torch_hub ATTN_BACKEND=xformers PYTHONPATH=$CODE:$R/3d_fixer PYTHONUNBUFFERED=1 \
    python -m genpoint3d.shape.evaluate.imagined $(printf "$R/look_kubric/%s " $PART) --weights $R/3d_fixer/weights/3D-Fixer \
    --stages $F/coarse_step005000.pt $F/fine_step005000.pt --out $MADE &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
deactivate
