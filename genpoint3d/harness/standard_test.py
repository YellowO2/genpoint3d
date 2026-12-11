import argparse
import json

import torch

from genpoint3d.harness.clips import MODES, check_inputs, split, stream, test_folder
from genpoint3d.harness.run import OUTPUTS, build, scored, seed_everything
from genpoint3d.harness.score import INPUTS, gaps, paired, summary, table, unscored_line

TESTS = ("quick", "full")
REAL = {"quick": ("adt",), "full": ("minival_adt", "minival_pstudio", "minival_drivetrack")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--synthetic", required=True)
    p.add_argument("--input", required=True, choices=INPUTS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--test", required=True, choices=TESTS)
    args = p.parse_args()
    out = OUTPUTS / args.run
    done = out / f"standard_test_{args.test}_{args.input}_{args.mode}.json"
    if done.exists():
        raise SystemExit(f"{args.run} already has this standard test, in {done}")
    real = REAL[args.test] if args.input == "estimated" else ()
    sets = {"synthetic": test_folder(args.synthetic), **{name: split(args.data, name) for name in real}}
    for paths in sets.values():
        check_inputs(paths, args.input, args.mode)
    with_official = args.test == "full" and args.mode == "tracking"
    ref = None
    if args.ref != "none":
        ref = json.loads((OUTPUTS / args.ref / done.name).read_text())
        if ref["synthetic_folder"] != args.synthetic:
            raise SystemExit(f"{args.ref} was tested on {ref['synthetic_folder']}, not {args.synthetic}")
    log = json.loads((out / "log.json").read_text())
    if log["evals"][-1]["step"] != log["steps"]:
        raise SystemExit(f"{args.run} stopped at step {log['evals'][-1]['step']} of {log['steps']}")
    seed_everything()
    model = build(log["model"])
    model.load_state_dict(torch.load(out / "model.pt"))
    settings = f"trained on {log['train_input']} inputs, tested on {args.input} inputs, {args.mode} mode, {args.test} test"
    result = {"synthetic_folder": args.synthetic, "train_input": log["train_input"], "input": args.input, "mode": args.mode,
              "test": args.test}
    for name, paths in sets.items():
        per_clip = {clip.name: scored(model, clip, truth, args.input, with_official)
                    for clip, truth in stream(paths, args.input, args.mode)}
        result[name] = {"summary": summary(list(per_clip.values())), "clips": per_clip}
        print(f"{name}, {len(per_clip)} clips, {settings}\n" + table({args.run: result[name]["summary"]}))
        if ref:
            print(gaps({f"minus {args.ref}, paired": paired(per_clip, ref[name]["clips"])}), flush=True)
    print(unscored_line([c for name in sets for c in result[name]["clips"].values()]))
    if not real:
        print("no real clips: TAPVid-3D has no true depth, so the true setting is synthetic only")
    done.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
