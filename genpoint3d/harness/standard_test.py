import argparse
import json

import torch

from genpoint3d.harness.baselines import scored
from genpoint3d.harness.clips import split, stream, test_folder
from genpoint3d.harness.run import OUTPUTS, build, predicted, seed_everything
from genpoint3d.harness.score import gaps, paired, score, summary, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--synthetic", required=True)
    args = p.parse_args()
    out = OUTPUTS / args.run
    done = out / "standard_test.json"
    if done.exists():
        raise SystemExit(f"{args.run} already has its standard test, in {done}")
    sets = {"synthetic": test_folder(args.synthetic), "adt": split(args.data, "adt")}
    ref = None
    if args.ref != "none":
        ref = json.loads((OUTPUTS / args.ref / "standard_test.json").read_text())
        if ref["synthetic_folder"] != args.synthetic:
            raise SystemExit(f"{args.ref} was tested on {ref['synthetic_folder']}, not {args.synthetic}")
    log = json.loads((out / "log.json").read_text())
    if log["evals"][-1]["step"] != log["steps"]:
        raise SystemExit(f"{args.run} stopped at step {log['evals'][-1]['step']} of {log['steps']}")
    seed_everything()
    model = build(log["model"])
    model.load_state_dict(torch.load(out / "model.pt"))
    result = {"synthetic_folder": args.synthetic}
    for name, paths in sets.items():
        per_clip, base = {}, {}
        for clip, truth in stream(paths):
            per_clip[clip.name] = score(predicted(model, clip), truth)
            for b, s in (scored(args.data, name, clip, truth) or {}).items():
                base.setdefault(b, {})[clip.name] = s
        result[name] = {"summary": summary(list(per_clip.values())), "clips": per_clip}
        print(f"{name}, {len(per_clip)} clips\n" + table({args.run: result[name]["summary"],
                                                          **{b: summary(list(v.values())) for b, v in base.items()}}))
        if not base:
            print(f"no tracker output for the {name} clips, so no baselines")
        rows = {f"minus {b}, paired": paired(per_clip, v) for b, v in base.items()}
        if ref:
            rows[f"minus {args.ref}, paired"] = paired(per_clip, ref[name]["clips"])
        if rows:
            print(gaps(rows), flush=True)
    done.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
