#!/bin/bash
# Step 3 check: FoundationPose as released (github NVlabs/FoundationPose, its Google Drive weights), model-based only, its venv; sources cloned on the login node into SRC first (the nodes have no git):
#   git clone -q --depth 1 https://github.com/NVlabs/FoundationPose $SRC/FoundationPose
#   git clone -q --depth 1 -b v0.7.9 https://github.com/facebookresearch/pytorch3d $SRC/pytorch3d
#   git clone -q --depth 1 https://github.com/NVlabs/nvdiffrast $SRC/nvdiffrast
set -euo pipefail
SRC=${FPOSE_SRC:-$HOME/scratch/foundationpose_src}
V=${FPOSE_VENV:-$HOME/scratch/venvs/foundationpose}
REPO=$SRC/FoundationPose
export TORCH_CUDA_ARCH_LIST=${ARCH:-8.0} MAX_JOBS=${JOBS:-16}

[ -f $V/bin/activate ] || python3 -m venv $V
source $V/bin/activate
pip install -q --upgrade pip setuptools wheel ninja
pip install -q torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
printf "torch==2.4.0\ntorchvision==0.19.0\n" > $SRC/pins.txt
pip install -q -r $REPO/requirements.txt pybind11 gdown -c $SRC/pins.txt
python -c "import torch; assert torch.__version__.startswith('2.4.0'), torch.__version__"
echo "=== python deps in"
command -v nvcc >/dev/null || { echo "no nvcc: load a CUDA module"; exit 1; }
[ "$(g++ -dumpversion | cut -d. -f1)" -ge 11 ] || { echo "g++ $(g++ -dumpversion): load gcc/11.2.0"; exit 1; }
build() {
  python -c "import $1" 2>/dev/null && return
  pip install -v --no-build-isolation $2 > $SRC/$1_build.log 2>&1 || { grep -n -i -E "error|fatal" $SRC/$1_build.log | head -40; exit 1; }
  echo "=== $1 in"
}
FORCE_CUDA=0 build pytorch3d $SRC/pytorch3d
build nvdiffrast $SRC/nvdiffrast

if [ ! -d $SRC/eigen-3.4.0 ]; then
  curl -sL --fail --retry 5 https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz | tar xz -C $SRC
fi
if [ ! -d $SRC/boost_1_84_0 ]; then
  curl -sL --fail --retry 5 https://archives.boost.io/release/1.84.0/source/boost_1_84_0.tar.gz | tar xz -C $SRC boost_1_84_0/boost
fi
mkdir -p $REPO/mycpp/build
g++ -O3 -std=c++14 -fopenmp -shared -fPIC -I$REPO/mycpp/include -I$SRC/eigen-3.4.0 -I$SRC/boost_1_84_0 $(python -m pybind11 --includes) \
  $REPO/mycpp/src/app/pybind_api.cpp $REPO/mycpp/src/Utils.cpp -o $REPO/mycpp/build/mycpp$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
echo "=== mycpp in"

W=$REPO/weights
[ -d $W/2023-10-28-18-33-37 ] && [ -d $W/2024-01-11-20-02-45 ] || gdown --folder https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i -O $W
ls -la $W/2023-10-28-18-33-37 $W/2024-01-11-20-02-45
cd $REPO
python -c "import torch, pytorch3d, nvdiffrast.torch, open3d, warp; from estimater import FoundationPose, mycpp; print(torch.__version__, torch.cuda.is_available(), mycpp.cluster_poses)"
echo "=== INSTALL DONE ==="
