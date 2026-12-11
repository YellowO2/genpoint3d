#!/bin/bash
# Step 3 check: ShapeR as released (github facebookresearch/ShapeR, weights facebook/ShapeR), its venv and weights; NSCC by default, the laptop with SHAPER_SRC, SHAPER_VENV, ARCH and a CUDA 12.8 toolkit (CUDA_HOME, nvcc on PATH) set.
set -euo pipefail
SRC=${SHAPER_SRC:-$HOME/scratch/shaper_src_ok}
V=${SHAPER_VENV:-$HOME/scratch/venvs/shaper_ok}
ARCH=${ARCH:-8.0}
JOBS=${JOBS:-16}
W=$SRC/weights
HF=https://huggingface.co

mkdir -p $SRC
[ -d $SRC/ShapeR ] || git clone -q --depth 1 https://github.com/facebookresearch/ShapeR $SRC/ShapeR
[ -d $SRC/torchsparse ] || git clone -q -b legacy https://github.com/nihalsid/torchsparse $SRC/torchsparse
[ -f $V/bin/activate ] || python3 -m venv $V
source $V/bin/activate
pip install -q --upgrade pip setuptools wheel ninja
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q numpy scipy tqdm hydra-core omegaconf matplotlib opencv-python-headless imageio easydict munch plyfile transformers trimesh scikit-image diffusers peft einops pymeshlab sophuspy fast_simplification scikit-learn timm torchdiffeq sentencepiece protobuf
echo "=== python deps in"

if [ ! -f $SRC/sparsehash/include/google/dense_hash_map ]; then
  cd $SRC
  curl -sL -o sparsehash.tgz https://github.com/sparsehash/sparsehash/archive/refs/tags/sparsehash-2.0.4.tar.gz
  tar xzf sparsehash.tgz
  cd sparsehash-sparsehash-2.0.4
  ./configure --prefix=$SRC/sparsehash -q
  make -s install-data
  ls $SRC/sparsehash/include/google
fi
command -v nvcc >/dev/null || { echo "no nvcc: load a CUDA module or put a CUDA 12.8 toolkit on PATH with CUDA_HOME"; exit 1; }
INC=$CUDA_HOME/include
[ -d $CUDA_HOME/targets/x86_64-linux/include ] && INC=$CUDA_HOME/targets/x86_64-linux/include
LIB=$CUDA_HOME/lib64
[ -d $LIB ] || LIB=$CUDA_HOME/lib
export CUDA_INCLUDE=$INC CUDA_LIB=$LIB SPHASH_INCLUDE=$SRC/sparsehash/include
export CPATH=$SPHASH_INCLUDE:$CUDA_INCLUDE:${CPATH:-}
if ! python -c "import torchsparse" 2>/dev/null; then
  TORCH_CUDA_ARCH_LIST="$ARCH" FORCE_CUDA=1 MAX_JOBS=$JOBS pip install -v --no-build-isolation $SRC/torchsparse > $SRC/torchsparse_build.log 2>&1 || { grep -n -i -E "error|fatal" $SRC/torchsparse_build.log | head -40; exit 1; }
fi
echo "=== torchsparse in"
python -c "import torch_cluster" 2>/dev/null || { pip uninstall -y -q torch_cluster || true; TORCH_CUDA_ARCH_LIST="$ARCH" FORCE_CUDA=1 MAX_JOBS=$JOBS pip install -q --no-build-isolation --no-binary torch_cluster --no-cache-dir torch_cluster; }
echo "=== torch_cluster in"

mkdir -p $W/t5-v1_1-xl $W/clip-vit-large-patch14
fetch() { [ -s "$2" ] || curl -sL --fail --retry 5 -o "$2" "$1"; ls -la "$2"; }
for f in 019-0-bfloat16.ckpt vae-088-0-bfloat16.ckpt config.yaml vae-config.yaml dinov2_vitl14_reg4_pretrain.pth; do
  fetch $HF/facebook/ShapeR/resolve/main/$f $W/$f
done
for f in config.json special_tokens_map.json spiece.model tokenizer_config.json pytorch_model.bin; do
  fetch $HF/google/t5-v1_1-xl/resolve/main/$f $W/t5-v1_1-xl/$f
done
for f in config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  fetch $HF/openai/clip-vit-large-patch14/resolve/main/$f $W/clip-vit-large-patch14/$f
done
fetch $HF/datasets/facebook/ShapeR-Evaluation/resolve/main/ADT1292__stool.pkl $W/ADT1292__stool.pkl
ln -sfn $W $SRC/ShapeR/checkpoints
python -c "import torch, torchsparse, torch_cluster, pymeshlab; print(torch.__version__, torch.cuda.is_available())"
echo "=== INSTALL DONE ==="
