set -euo pipefail
module load cuda/12.2.2
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CLIPS=${CLIPS:-train1462}
NAME=$1 WARM=$2 STEPS=$3
shift 3
INIT="--init $WARM"
[ "$WARM" != scratch ] || INIT=
mkdir -p outputs/$NAME
case " $* " in *" --last_passes "*) bash scripts/warm_tokens.sh ;; esac
for _ in 1 2 3 4 5; do
  TRY=$(($(ls outputs/$NAME | sort -n | tail -1) + 1))
  FOUND=$(find outputs/$NAME -name 'step*.resume.pt' -printf '%f %p\n' | sort -V | tail -1 | cut -d' ' -f2)
  case "$FOUND" in *"/step$STEPS.resume.pt") echo "finished"; exit 0 ;; esac
  [ -z "$FOUND" ] || INIT="--init ${FOUND%.resume.pt}.pt --resume"
  python -u -m genpoint3d.model.shape_slots genpoint3d/inputs/$CLIPS.txt --val genpoint3d/inputs/val20.txt --batch 8 --workers 14 --steps $STEPS --every 1000 $INIT --seed $TRY --out outputs/$NAME/$TRY "$@" || echo "try $TRY stopped, code $?"
done
exit 1
