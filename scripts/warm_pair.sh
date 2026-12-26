set -euo pipefail
module load cuda/12.2.2
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
NAME=$1 WARM=$2 STEPS=$3
shift 3
CLIPS=genpoint3d/inputs/train1462.txt
VAL=genpoint3d/inputs/val20.txt
python -c "from genpoint3d.model.shape_slots import *; on_disk(listed(['$CLIPS', '$VAL']), [SOLIDS])"
case " $* " in *" --last_passes "*) python -u -m genpoint3d.inputs.pi4_tokens $CLIPS $VAL --kinds pi4late pi4geometry ;; esac
python -u -m genpoint3d.model.shape_slots $CLIPS --val $VAL --batch 8 --workers 14 --steps $STEPS --every 1000 --init $WARM --out outputs/$NAME "$@"
