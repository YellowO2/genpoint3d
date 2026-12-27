import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ACCOUNTS = dict(nscc=("yhuang01", "personal-yhuang01"), nscc2=("ysong018", "personal-ysong018"))
START, START_BASE = "genpoint3d_day/day_start.pt", "genpoint3d_day/day_start_base.pt"
COMMON = "--mask_loss --squared_turning"
ARMS = {
    "day_point_1462": ("nscc2", "genpoint3d_day", "train1462", START, 30000, f"{COMMON} --reference_point"),
    "day_point_surface_1462": ("nscc2", "genpoint3d_day", "train1462", START, 30000, f"{COMMON} --reference_point --surface_points"),
    "day_free_1462": ("nscc2", "genpoint3d_day2", "train1462", START, 30000, f"{COMMON} --reference_point --scale_free"),
    "day_decay_1462": ("nscc2", "genpoint3d_day2", "train1462", START, 30000, f"{COMMON} --reference_point --weight_decay .05 --any_origin"),
    "day_moved_1462": ("nscc2", "genpoint3d_day3", "train1462", START, 30000, f"{COMMON} --reference_point --moved_points"),
    "fit50_surface": ("nscc2", "genpoint3d_day", "train50", START, 7500, f"{COMMON} --reference_point --surface_points"),
    "day_point": ("nscc", "genpoint3d_day", "train3280", START, 30000, f"{COMMON} --reference_point"),
    "day_base": ("nscc", "genpoint3d_day", "train3280", START_BASE, 30000, COMMON),
    "day_point_surface": ("nscc", "genpoint3d_day", "train3280", START, 30000, f"{COMMON} --reference_point --surface_points"),
    "day_whole_video_point": ("nscc", "genpoint3d_day", "train3280", START, 30000, f"{COMMON} --reference_point --whole_video"),
}
NOTES = dict(nscc=("more_notes_0", "more_notes_1", "more_notes_2", "more_notes_3", "more_notes_repair"), nscc2=())
NOTES_JOBS = dict(nscc="26580080 26580081 26580082 26580083 26580383", nscc2="")
NEWEST_CODE, NEXT_STEPS, STEPS_A_PIECE = "genpoint3d_day3", 10000, 5000
OMEN = "outputs/shape_slots/nscc_saves"
COLUMNS = {"place": "body_place_cm", "scaled": "body_place_scaled_cm", "far turn": "far_turning", "static": "apd_static", "seen": "apd_moving_seen", "hidden": "apd_moving_hidden", "moved_off": "moved_off_cm", "far moved_off": "far_moved_off_cm"}

LOOK = r"""
cd ~/scratch
say() { echo "$@" >&2; }
JOBS=$(qselect -u $USER)
[ -z "$JOBS" ] || qstat -f $JOBS | tr -d '\t' | awk '/^Job Id/{id=$3} /^ *Job_Name/{name=$3} /^ *job_state/{state=$3} /^ *resources_used.walltime/{used=$3} /^$/{if(id)print name, state, id, used; id=used=""} END{if(id)print name, state, id, used}' > .after_login.jobs
[ -n "$JOBS" ] || : > .after_login.jobs
say "all jobs: $(awk '{n[$2]++} END{for(s in n)printf "%s %s  ", n[s], s}' .after_login.jobs)"
FILES=.after_login.jobs
while read -r ARM FOLDER STEPS; do
  say; say "$ARM: $(awk -v a=$ARM '$1==a{printf "%s %s %s  ", $2, $3, $4}' .after_login.jobs)"
  LOG=$ARM.live.log
  if [ -f $LOG ]; then
    say "  log written $(( ($(date +%s) - $(stat -c %Y $LOG)) / 60 )) min ago; $(tail -c 200000 $LOG | grep -aoE '^step [0-9]+ total [0-9.naif]+' | tail -1)"
    tail -c 2000000 $LOG | grep -aE 'Error|Killed|walltime|stopped, code|No such file|not enough' | tail -4 | cut -c1-240 | sed 's/^/  /' >&2
  else say "  no log yet"; fi
  OUT=$FOLDER/outputs/$ARM
  ls $OUT/*/scores.txt >/dev/null 2>&1 || continue
  FILES="$FILES $(echo $OUT/*/scores.txt)"
  BEST=$(cat $OUT/*/scores.txt | awk '$3=="val"{for(i=4;i<NF;i++)if($i=="body_place_cm"){print $(i+1), $2; break}}' | sort -n | while read -r CM STEP; do F=$(ls $OUT/*/step$STEP.pt 2>/dev/null | tail -1); [ -z "$F" ] || { echo $F; break; }; done)
  [ -z "$BEST" ] || { say "  best val save $BEST"; FILES="$FILES $BEST"; }
done <<< "$ARMS"
for NAME in $NOTES; do
  say; say "$NAME: $(awk -v a=$NAME '$1==a{printf "%s %s %s  ", $2, $3, $4}' .after_login.jobs)"
  tail -qn 4 $NAME.live.log ~/$NAME.log 2>&1 | cut -c1-240 | sed 's/^/  /' >&2
done
for ID in $NOTES_JOBS; do
  say "  $ID $(qstat -xf $ID 2>&1 | tr -d '\t' | grep -E 'job_state|Exit_status|comment|stime|resources_used.walltime|qstat:' | tr '\n' ';' | cut -c1-400)"
done
md5sum $FILES > .after_login.md5
tar c .after_login.md5 $FILES
"""


def submit(name, host, folder, clips, init, steps, flags, pieces):
    user, project = ACCOUNTS[host]
    code = f"~/scratch/{folder}"
    return f"""RUN={name} ssh -o BatchMode=yes {host} 'J=; for i in $(seq {pieces}); do J=$(qsub -N {name} ${{J:+-W depend=afterany:$J}} -q normal -P {project} -l select=1:ncpus=16:ngpus=1:mem=110gb -l walltime=02:00:00 -o /home/users/ntu/{user}/{name}.log -v CMD="CLIPS={clips} bash {code}/scripts/warm_pair.sh {name} ~/scratch/{init} {steps} {flags}" {code}/scripts/run.pbs); echo $J; done'"""


def look(host, kept):
    if subprocess.run(["ssh", "-O", "check", host], capture_output=True).returncode:
        print(f"== {host}: not logged in, the user runs ~/projects/compute/nscc/nscc_connect.sh")
        return False
    print(f"== {host}", flush=True)
    arms = "\n".join(f"{a} {v[1]} {v[4]}" for a, v in ARMS.items() if v[0] == host)
    script = f"ARMS='{arms}'\nNOTES='{' '.join(NOTES[host])}'\nNOTES_JOBS='{NOTES_JOBS[host]}'\n{LOOK}"
    packed = kept / f"{host}.tar"
    with open(packed, "wb") as out:
        subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", host, "bash -s"], input=script.encode(), stdout=out, check=True)
    with open(packed, "rb") as given:
        subprocess.run(["ssh", "omen", f"mkdir -p {OMEN}/{host} && cd {OMEN}/{host} && tar x && md5sum --quiet -c .after_login.md5 && echo 'every copy on omen matches its md5: ~/{OMEN}/{host}'"], stdin=given, check=True)
    return True


def read(host, kept):
    jobs, scored, saves = {}, {}, {}
    with tarfile.open(kept / f"{host}.tar") as packed:
        for name in packed.getnames():
            if name == ".after_login.jobs":
                for line in packed.extractfile(name).read().decode().splitlines():
                    jobs.setdefault(line.split()[0], []).append(line.split()[1])
            elif name.endswith("scores.txt"):
                for line in packed.extractfile(name).read().decode().splitlines():
                    step, part = re.match(r"step (\d+) (\S+)", line).groups()
                    values = dict(re.findall(r" (\w+) (-?[\d.]+|nan)(?= |$)", line.split(" per clip ")[0]))
                    scored.setdefault(name.split("/")[2], {}).setdefault(part, {})[int(step)] = {k: float(v) for k, v in values.items()}
            elif name.endswith(".pt"):
                saves[name.split("/")[2]] = name
    return jobs, scored, saves


def row(arm, step, parts):
    val, train = (parts.get(part, {}).get(step, {}) for part in ("val", "train"))
    cells = [val.get(k) for k in COLUMNS.values()] + [train.get("body_place_cm"), train.get("far_turning")]
    return f"{arm:24}{step:>6}" + "".join(f"{'missing' if v is None else f'{v:.3f}' if v < 1 else f'{v:.1f}':>15}" for v in cells)


def report(hosts, kept):
    jobs, scored, saves = {}, {}, {}
    for host in hosts:
        for all_of, new in zip((jobs, scored, saves), read(host, kept)):
            all_of.update(new)
    begun = {arm: parts for arm, parts in scored.items() if any(parts.get("val", {}))}
    header = f"{'arm':24}{'step':>6}" + "".join(f"{name:>15}" for name in (*COLUMNS, "train place", "train far turn"))
    best = {arm: min(filter(None, parts["val"]), key=lambda s: parts["val"][s]["body_place_cm"]) for arm, parts in begun.items()}
    print(f"\nEach arm at its best val step (lowest place)\n{header}")
    for arm in begun:
        print(row(arm, best[arm], begun[arm]))
    if begun:
        shared = max(set.intersection(*(set(parts["val"]) for parts in begun.values())))
        print(f"\nEach arm at the last common step, {shared}\n{header}")
        for arm in begun:
            print(row(arm, shared, begun[arm]))
    for arm in begun:
        missing = [name for name, key in COLUMNS.items() if key not in begun[arm]["val"][best[arm]]]
        if missing and arm in saves:
            print(f"{arm} does not print {', '.join(missing)}: rescore ~/{OMEN}/{ARMS[arm][0]}/{saves[arm]} on omen")
    for arm, (host, folder, clips, init, steps, flags) in ARMS.items():
        reached = max(scored.get(arm, {}).get("val", [0]))
        if host in hosts and arm not in jobs and reached < steps:
            print(f"\n{arm} has no job left and is at {reached} of {steps}. It goes on from its last save with:\n{submit(arm, host, folder, clips, init, steps, flags, -(-(steps - reached) // STEPS_A_PIECE))}")
    judged = [arm for arm in begun if arm.startswith("day_") and arm in saves]
    if judged:
        first = min(judged, key=lambda arm: begun[arm]["val"][best[arm]]["body_place_cm"])
        host, _, clips, _, _, flags = ARMS[first]
        print(f"\nNext arms from the best day arm, {first} (~/scratch/{NEWEST_CODE} must hold the newest code on {host}):")
        for name, more in {"next_same": "", "next_moved": " --moved_points"}.items():
            if not more or more not in flags:
                print(submit(name, host, NEWEST_CODE, clips, saves[first], NEXT_STEPS, flags + more, NEXT_STEPS // STEPS_A_PIECE) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as kept:
        hosts = [host for host in sys.argv[1:] or ACCOUNTS if look(host, Path(kept))]
        if hosts:
            report(hosts, Path(kept))
