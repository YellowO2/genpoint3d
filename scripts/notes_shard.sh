set -euo pipefail
module load cuda/12.2.2
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
NAMES=$(awk -v shard=$1 'NR % 4 == shard' genpoint3d/inputs/train3280.txt)
python -u -m genpoint3d.inputs.pi4_tokens $NAMES --kinds pi4motion pi4camera
python -u - $NAMES <<'P'
import sys
from torch.utils.data import DataLoader
from genpoint3d.model.shape_slots import SOLIDS, Clips, on_disk
names = sys.argv[1:]
on_disk(names, [SOLIDS])
print(sum(1 for _ in DataLoader(Clips(names), None, num_workers=14)), "clips loaded whole, of", len(names))
P
