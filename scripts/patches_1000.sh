set -euo pipefail
ROOT=${ROOT:-$HOME/scratch}
cd $ROOT/genpoint3d_thousand
export PYTHONPATH=$PWD
train="python -u -m genpoint3d.model.patch_shapes train"

fit=$ROOT/patches_24_again.live.log
if [ ! -f $ROOT/genpoint3d_patch/outputs/patches_24_again/finished ]; then
  echo "no finished patches_24_again, so the 24 scenes are fitted here first"
  fit=$ROOT/patches_24_here.live.log
  $train --blocks 24 --batch 24 --asked 512 --rounds 2 --rate 1e-3 --steps 3000 --every 500 --scored 24 --stop --out outputs/patches_24_here "$@" > $fit 2>&1
fi

grep "trained on" $fit | tail -1 | awk '
  BEGIN { split("over_half .9 right_kind_well .9 over_half_small .75 over_half_middle .8 over_half_big .8", bars) }
  { for (i = 1; i < NF; i++) if (!($i in said)) said[$i] = $(i + 1); lines++ }
  END {
    if (lines != 1) { print "no scores in the 24-scene log"; exit 2 }
    for (i = 1; i in bars; i += 2) {
      if (said[bars[i]] !~ /^[0-9]+[.][0-9]+$/) { print "no number for " bars[i] ": " said[bars[i]]; exit 2 }
      print bars[i], said[bars[i]], "bar", bars[i + 1]
      if (said[bars[i]] + 0 < bars[i + 1] + 0) low = 1
    }
    print low ? "24 scenes FAILED" : "24 scenes PASSED"
    exit low
  }' || { echo "stopped before the thousand scenes"; exit 1; }

$train --blocks 1000 --batch 32 --asked 256 --rounds 2 --rate 1e-3 --steady --hours 7.6 --every 1000 --later 2500 --scored 10 --held-out 20 --taught-by 4000 --workers 8 --out outputs/patches_1000 $([ -f outputs/patches_1000/step.pt ] && echo --resume) "$@" >> $ROOT/patches_1000.live.log 2>&1
