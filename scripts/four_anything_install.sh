set -euo pipefail
SRC=$HOME/scratch/a4d_src
python -m venv $HOME/scratch/venvs/a4d
source $HOME/scratch/venvs/a4d/bin/activate
pip install -q --upgrade pip wheel setuptools
grep -vE "vggt-omega|MoGe|pytorch3d|rembg|onnxruntime|miropsota" $SRC/4danything/requirements.txt > $SRC/requirements_a4d.txt
pip install -q -r $SRC/requirements_a4d.txt
pip install -q --no-deps $SRC/utils3d $SRC/moge
pip install -q click matplotlib
python -c "import torch; print('torch', torch.__version__, torch.version.cuda)"
export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16
pip install --no-build-isolation $SRC/pytorch3d 2>&1 | tail -3
pip install -q --no-deps -e $SRC/4danything
cd $SRC/4danything
python -c "import anything4d; from anything4d.pipeline.video_to_4d import VideoTo4DPipeline; from pytorch3d.ops import knn_points; import pytorch3d._C, spconv, xformers, gsplat; print('IMPORTS OK')"
