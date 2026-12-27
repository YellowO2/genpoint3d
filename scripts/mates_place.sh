set -euo pipefail
ROOT=${ROOT:-$HOME/scratch}
FROM=${FROM:-$ROOT/genpoint3d_patch/outputs/patches_24_again/step.pt}
cd ${HERE:-$ROOT/genpoint3d_mates_place}
export PYTHONPATH=$PWD
out=outputs/mates_place
mkdir -p $out

python - $FROM $out/step.pt <<'PY'
import sys, torch
kept = torch.load(sys.argv[1], map_location="cpu")
new = {"trust_place.weight": torch.zeros_like(kept["model"]["trust_form.weight"]), "trust_place.bias": torch.zeros_like(kept["model"]["trust_form.bias"])}
for name, value in new.items():
    assert name not in kept["model"]
    kept["model"][name], kept["averaged"][f"module.{name}"] = value, value.clone()
    kept["optimizer"]["param_groups"][0]["params"].append(len(kept["optimizer"]["param_groups"][0]["params"]))
torch.save(kept, sys.argv[2])
PY

python -u -m genpoint3d.model.patch_shapes train --blocks 24 --batch 24 --asked 512 --rounds 2 --rate 1e-3 --resume --more 5000 --steady --fall 500 --every 500 --scored 24 --stop --better-by 1500 --out $out "$@" > ${LOG:-$ROOT/mates_place.live.log} 2>&1
