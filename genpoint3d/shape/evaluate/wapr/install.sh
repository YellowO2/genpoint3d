#!/bin/bash
# Step 3 check: WAPR as released (github WangYuLin-SEU/WAPR, its Hugging Face weights SEU-WYL/WAPR), torch backend and nvdiffrast renderer, its venv; WAPR cloned on the login node into SRC first (the nodes have no git), nvdiffrast built from the FoundationPose sources' clone:
#   git clone -q --depth 1 https://github.com/WangYuLin-SEU/WAPR $SRC/WAPR
set -euo pipefail
SRC=$HOME/scratch/wapr_src
V=$HOME/scratch/venvs/wapr
NVDIFFRAST=$HOME/scratch/foundationpose_src/nvdiffrast
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16 WAPR_CACHE_DIR=$HOME/scratch/wapr_cache

[ -f $V/bin/activate ] || python3 -m venv $V
source $V/bin/activate
pip install -q --upgrade pip setuptools wheel ninja
pip install -q torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
printf "torch==2.4.0\ntorchvision==0.19.0\n" > $SRC/pins.txt
pip install -q -r $SRC/WAPR/requirements.txt opencv-python-headless scipy -c $SRC/pins.txt
python -c "import torch; assert torch.__version__.startswith('2.4.0'), torch.__version__"
echo "=== python deps in"
command -v nvcc >/dev/null || { echo "no nvcc: load a CUDA module"; exit 1; }
[ "$(g++ -dumpversion | cut -d. -f1)" -ge 11 ] || { echo "g++ $(g++ -dumpversion): load gcc/11.2.0"; exit 1; }
if ! python -c "import nvdiffrast.torch" 2>/dev/null; then
  pip install -v --no-build-isolation $NVDIFFRAST > $SRC/nvdiffrast_build.log 2>&1 || { grep -n -i -E "error|fatal" $SRC/nvdiffrast_build.log | head -40; exit 1; }
fi
echo "=== nvdiffrast in"

cd $SRC/WAPR
python -c "from wapr.download_assets import check_and_fetch_pack; check_and_fetch_pack('wapr_sapr_wbps')"
ls -la $WAPR_CACHE_DIR/cache/weights
WAPR_BACKEND=torch WAPR_RENDERER=nvdiffrast python -c "import torch, nvdiffrast.torch, cv2, kornia, trimesh, scipy; from wapr.estimator import WAPREstimator; from wapr.tracking import track_many_categories_many_instances; print(torch.__version__)"
echo "=== INSTALL DONE ==="
