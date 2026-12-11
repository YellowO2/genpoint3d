import argparse
from pathlib import Path

from genpoint3d.harness.baselines import guess
from genpoint3d.harness.clips import split, stream
from genpoint3d.harness.run import predicted, seed_everything
from genpoint3d.harness.score import gaps, given_frames, paired, score, summary, table, to_first_camera
from genpoint3d.model import Model

STATIC_FLOOR = 0.5
BASELINES = {"stays_where_last_seen": False, "keeps_last_seen_speed": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--clips", type=int, required=True)
    p.add_argument("--unseen", type=Path, required=True)
    args = p.parse_args()
    seed_everything()
    model = Model()
    per = {name: {} for name in ("week14", *BASELINES)}
    for clip, truth in stream(split(args.data, "val")[: args.clips], "true"):
        per["week14"][clip.name] = score(predicted(model, clip), truth)
        world = to_first_camera(truth.tracks, truth.world_to_cam)
        for name, with_speed in BASELINES.items():
            per[name][clip.name] = score(guess(world, truth.visible, clip.query_t, given_frames(truth), with_speed), truth)
        print(clip.name, {k: round(v, 3) for k, v in per["week14"][clip.name].items() if not k.endswith("_n")}, flush=True)
    unseen = set(args.unseen.read_text().split())
    for label, keep in (("all val clips", lambda name: True), ("val clips the start model never trained on", unseen.__contains__)):
        chosen = {name: {c: s for c, s in v.items() if keep(c)} for name, v in per.items()}
        print(f"{label}, {len(chosen['week14'])} clips")
        print(table({name: summary(list(v.values())) for name, v in chosen.items()}))
        print(gaps({f"week14 minus {b}, paired": paired(chosen["week14"], chosen[b]) for b in BASELINES}), flush=True)
    sums = {name: summary(list(v.values())) for name, v in per.items()}
    if not sums["week14"]["static"][0] >= STATIC_FLOOR:
        raise SystemExit(f"static {sums['week14']['static'][0]:.3f} under {STATIC_FLOOR}: the adapter is wrong")


if __name__ == "__main__":
    main()
