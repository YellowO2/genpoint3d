set -euo pipefail
cd $HOME/scratch
module load python/3.11.7-gcc11
source venvs/fyp/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_HOME=$HOME/scratch/hf
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
scenes=$HOME/scratch/cache/blocks384 out=$HOME/scratch/outputs/first_real_training
mkdir -p $out/check $out/real

(cd genpoint3d_all && OMP_NUM_THREADS=1 PYTHONPATH=$PWD:$HOME/scratch/igl_only python -u -m genpoint3d.inputs.pieces --workers 12) > >(sed -u 's/^/distances: /') 2>&1 &
distances=$!

lists_of() {
  (cd genpoint3d_all && OMP_NUM_THREADS=4 PYTHONPATH=$PWD python -u scripts/true_lists.py every_scene --save plain_256_12000 --together 16 --called $1) || echo "LISTS OF $1 CRASHED"
}
made() { echo "$(ls $scenes | grep -c '^b.*\.lists\.npz$') of $(ls $scenes | grep -c '^b.*\.scene\.npz$') scenes have lists"; }
all_lists() {
  while kill -0 $distances 2>/dev/null; do
    lists_of b1; lists_of b95; made; sleep 60
  done
  lists_of b; lists_of b; made
}
all_lists > >(sed -u 's/^/lists: /') 2>&1 &
lists=$!

settings=$HOME/scratch/first_real_training.settings
for minute in $(seq 120); do
  [ -f $settings ] && break
  echo "$(date) waiting for $settings"
  sleep 60
done
cat $settings
source $settings
cd $HOME/scratch/$CODE
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD
sha256sum genpoint3d/model/patch_shapes.py
same="--batch 24 --asked 512 --rounds 2 --rate 1e-3 --warm 500 --every 1000 --held-out 8 $FLAGS"
again() { [ -f $1/step.pt ] && echo --resume || true; }

if [ ! -f $out/check/passed ]; then
  python -u -m genpoint3d.model.patch_shapes train --blocks 24 --steps 5000 --also 500 --scored 24 $same --out $out/check $(again $out/check) 2>&1 | tee -a $out/check/log
  grep "step 5000 trained on" $out/check/log | tail -1 | tr ' ' '\n' | awk '
    BEGIN { least["found_big"] = .85; least["found_middle"] = .6; least["wall_near"] = .85; least["floor_near"] = .85; most["sight_blocked"] = .15 }
    (last in least) || (last in most) { ok = $1 ~ /^[0-9.]+$/ && ((last in least) ? $1 >= least[last] : $1 <= most[last]); print "24 scenes:", last, $1, ok ? "passed" : "FAILED"; read++; bad += !ok }
    { last = $1 }
    END { exit !(read == 5 && !bad) }' || {
    echo "24 SCENES FAILED, no real training. still_24_form for comparison:"
    grep "trained on" $HOME/scratch/still_24_form.live.log | tail -1
    kill $lists $distances 2>/dev/null
    exit 1
  }
  touch $out/check/passed
fi

echo "24 scenes passed at $SECONDS s, waiting for the last lists"
wait $lists || echo "LISTS ENDED BADLY"
[ -f $out/real/steps ] || echo $(((86400 - 2400 - SECONDS) * 100 / HUNDREDTHS_A_STEP / 1000 * 1000)) > $out/real/steps
steps=$(cat $out/real/steps)
echo "real training, $steps steps, from $SECONDS s"
python -u -m genpoint3d.model.patch_shapes train --every-scene --fewest 300 --scored 16 --workers 14 --flat-by 0 --steps $steps $same --out $out/real $(again $out/real) 2>&1 | tee -a $out/real/log
