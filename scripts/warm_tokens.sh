set -euo pipefail
module load cuda/12.2.2
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
python -u -m genpoint3d.inputs.pi4_tokens genpoint3d/inputs/train1462.txt genpoint3d/inputs/val20.txt --kinds pi4late pi4geometry
