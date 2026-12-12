import argparse

from genpoint3d.evaluate.baselines import guess
from genpoint3d.data.clips import split, stream
from genpoint3d.week14.run import scored, seed_everything
from genpoint3d.evaluate.score import gaps, given_frames, paired, score, summary, table, to_first_camera
from genpoint3d.week14.model import Model

STATIC_FLOOR = 0.5
BASELINES = {"stays_where_last_seen": False, "keeps_last_seen_speed": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--clips", type=int, required=True)
    args = p.parse_args()
    seed_everything()
    model = Model()
    per = {name: {} for name in ("week14", *BASELINES)}
    for clip, truth in stream(split(args.data, "val")[: args.clips], "true", "tracking"):
        per["week14"][clip.name] = scored(model, clip, truth, "true", False)
        world = to_first_camera(truth.tracks, truth.world_to_cam)
        for name, with_speed in BASELINES.items():
            per[name][clip.name] = score(guess(world, truth.visible, clip.query_t, given_frames(truth), with_speed),
                                         truth.visible, truth.world_to_cam, truth, "true", False)
        print(clip.name, {k: round(v, 3) for k, v in per["week14"][clip.name].items() if not k.endswith("_n")}, flush=True)
    sums = {name: summary(list(v.values())) for name, v in per.items()}
    print(f"{len(per['week14'])} val clips, true inputs, tracking mode")
    print(table(sums))
    print(gaps({f"week14 minus {b}, paired": paired(per["week14"], per[b]) for b in BASELINES}), flush=True)
    if not sums["week14"]["static"][0] >= STATIC_FLOOR:
        raise SystemExit(f"static {sums['week14']['static'][0]:.3f} under {STATIC_FLOOR}: the adapter is wrong")


if __name__ == "__main__":
    main()
