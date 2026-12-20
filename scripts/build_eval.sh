#!/bin/bash
# stage 3's build box on Kubric val: cubes built from the first K frames each object is seen in, decoded, shape scored; then stage 1 on the full build's cubes as 128³ boxes, with correct tuned on them
set -e
WEIGHTS=$1
OUT=$2
AGES=${AGES:-"1 2 4 8 24"}
cd ~/genpoint3d
for k in $([ "$SHAPES" = 0 ] || echo $AGES); do
  ~/venvs/fyp/bin/python -m genpoint3d.model.fourd.build make --data ~/data --weights $WEIGHTS --frames $k --out $OUT/$k
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$HOME/src/TRELLIS.2:$PWD ~/venvs/trellis2/bin/python -m genpoint3d.model.fourd.decode --cubes $OUT/$k/cubes --out $OUT/$k/decoded
  ~/venvs/fyp/bin/python -m genpoint3d.model.fourd.build score --data ~/data --frames $k --out $OUT/$k | grep -v "^0000"
done
[ "$STAGE1" = 0 ] && exit 0
PYTHONPATH=$HOME/src/TRELLIS.2:$PWD ~/venvs/trellis2/bin/python -m genpoint3d.model.fourd.blocks --cubes $OUT/24/cubes --like $OUT/24/shapes --out $OUT/blocks128 --steps 1
PYTHONPATH=$PWD:$HOME/foundationpose_src/FoundationPose ~/venvs/foundationpose/bin/python -m genpoint3d.model.fourd.stage1 --data ~/data --out $OUT/stage1 --cache ~/scratch/cache/kubric_frames384 --clips 10 --only refined --finder ~/outputs/find_memory/find.pt --predictor ~/outputs/predict_memory_cool/predict.pt --correct ~/outputs/correct_blocks128/refiner_best.pt --shapes $OUT/blocks128 --shapes-by-clip --workers 3 2>&1 | grep "^mean"
