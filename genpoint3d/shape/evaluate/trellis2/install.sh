#!/bin/bash
# Step 3 check: TRELLIS.2 as released (github microsoft/TRELLIS.2, weights microsoft/TRELLIS.2-4B), shape part only, its venv and weights; sources cloned on the login node into SRC first (the nodes have no git).
set -euo pipefail
SRC=${TRELLIS2_SRC:-$HOME/scratch/trellis2_src}
V=${TRELLIS2_VENV:-$HOME/scratch/venvs/trellis2}
W=$SRC/weights
HF=https://huggingface.co
export TORCH_CUDA_ARCH_LIST=${ARCH:-8.0} MAX_JOBS=${JOBS:-16}

[ -f $V/bin/activate ] || python3 -m venv $V
source $V/bin/activate
pip install -q --upgrade pip setuptools wheel ninja
pip install -q torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post3 --index-url https://download.pytorch.org/whl/cu124
pip install -q imageio tqdm easydict opencv-python-headless trimesh transformers==4.57.1 zstandard plyfile kornia timm scipy safetensors huggingface_hub pillow
echo "=== python deps in"
command -v nvcc >/dev/null || { echo "no nvcc: load a CUDA module"; exit 1; }
build() {
  python -c "import $1" 2>/dev/null && return
  pip install -v --no-build-isolation ${3:-} $2 > $SRC/$1_build.log 2>&1 || { grep -n -i -E "error|fatal" $SRC/$1_build.log | head -40; exit 1; }
  echo "=== $1 in"
}
build cumesh $SRC/CuMesh
build flex_gemm $SRC/FlexGEMM
build nvdiffrast $SRC/nvdiffrast
build o_voxel $SRC/TRELLIS.2/o-voxel --no-deps

fetch() { mkdir -p $(dirname $2); [ -s "$2" ] || curl -sL --fail --retry 5 ${3:+-H "Authorization: Bearer $3"} -o "$2" "$1"; ls -la "$2"; }
fetch $HF/microsoft/TRELLIS.2-4B/resolve/main/pipeline.json $W/pipeline.json
for m in ss_flow_img_dit_1_3B_64_bf16 shape_dec_next_dc_f16c32_fp16 slat_flow_img2shape_dit_1_3B_512_bf16 slat_flow_img2shape_dit_1_3B_1024_bf16; do
  for e in json safetensors; do fetch $HF/microsoft/TRELLIS.2-4B/resolve/main/ckpts/$m.$e $W/ckpts/$m.$e; done
done
for e in json safetensors; do
  fetch $HF/microsoft/TRELLIS-image-large/resolve/main/ckpts/ss_dec_conv3d_16l8_fp16.$e $W/microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.$e
done
TOKEN=$(cat $HOME/.cache/huggingface/token)
for f in config.json model.safetensors; do
  fetch $HF/facebook/dinov3-vitl16-pretrain-lvd1689m/resolve/main/$f $W/dinov3-vitl16/$f $TOKEN
done
python -c "import torch, xformers, cumesh, flex_gemm, nvdiffrast.torch, o_voxel; print(torch.__version__, torch.cuda.is_available())"
echo "=== INSTALL DONE ==="
