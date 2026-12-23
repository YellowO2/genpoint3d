# the map from many clips: every leg first prepares the street clips that have arrived, then goes on from the last leg
set -euo pipefail
OUT=~/outputs/one_brain/$1; LEG=$2; LAST=$3; START=$4
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
done_steps=$(ls "$OUT" | sed -n "s/^step\([0-9]*\)\.npy$/\1/p" | sort -n | tail -1)
for ((steps = ${done_steps:-0} + LEG; steps <= LAST; steps += LEG)); do
    PYTHONPATH=$PWD:$HOME/src/Pi4 ~/venvs/pi4/bin/python -W ignore -m genpoint3d.inputs.street --small --most 700
    if [ -f "$OUT/resume.pt" ]; then from=(--resume "$OUT/resume.pt"); else from=(--init "$START"); fi
    PYTHONPATH=$PWD ~/venvs/fyp/bin/python -W ignore -m genpoint3d.model.fourd.one_brain --streets --movi-every 4 --given 12 --frames 4 --batch 4 --steps $steps --every 250 --lr 1e-5 "${from[@]}" --out "$OUT"
done
