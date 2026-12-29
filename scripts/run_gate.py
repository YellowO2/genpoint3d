import argparse
import json
import re
import sys
import time
from pathlib import Path

ALLOWED = Path(__file__).parent.parent / "local" / "runs_allowed"
COMMAND = r"(?m)(?:^|[;&|(])\s*(?:\w+=\S+\s+)*"
MACHINE = re.compile(COMMAND + r"(?:\S*/)?(?:ssh|nscc\.sh|qsub)\s")
STARTS = re.compile(r"\b(?:nohup|setsid|qsub|tmux|screen)\b|(?<![&>|])&[ \t]*(?=['\"\n]|$|sleep|wait|echo)")
PYTHON = re.compile(r"python\S* .*(?:\.py|-m )")
NAME = re.compile(COMMAND.removesuffix(r"(?:\w+=\S+\s+)*") + r"(?:\w+=\S+\s+)*RUN=([\w.-]+)\s")
GIVES = re.compile(COMMAND + r"(?:python\S*\s+)?\S*run_gate\.py\s+allow|runs_allowed/")
HOURS = 12


def refusal(call):
    given = call["tool_input"]
    text = given.get("command") or given.get("file_path") or ""
    if GIVES.search(text) and call.get("agent_type") != "speed":
        return "Only the speed agent can allow a run. Send it the run's name, the command, and what we do if it works and if it does not."
    name = NAME.search(text)
    starts = name or STARTS.search(text) or (given.get("run_in_background") and PYTHON.search(text))
    if call["tool_name"] != "Bash" or not MACHINE.search(text) or not starts:
        return None
    if not name:
        return "This starts a run. Ask the speed agent first, then start it with RUN=<name> in front of the command. If it says no, do not start it: the user decides."
    ticket = ALLOWED / name[1]
    if not ticket.exists() or time.time() - ticket.stat().st_mtime > HOURS * 3600:
        return f"The speed agent has not allowed a run named {name[1]}, or its yes is used or too old. If it said no, do not start it: the user decides."
    ticket.unlink()
    return None


def main():
    if len(sys.argv) == 1:
        reason = refusal(json.load(sys.stdin))
        if reason:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}}))
        return
    p = argparse.ArgumentParser()
    p.add_argument("allow", choices=["allow"]); p.add_argument("name")
    p.add_argument("--known", required=True, help="the nearest rows of results.tsv, and why they do not answer it"); p.add_argument("--if-yes", required=True); p.add_argument("--if-no", required=True)
    args = p.parse_args()
    assert args.if_yes.strip().lower() != args.if_no.strip().lower(), "the next step is the same either way: the run is not needed"
    ALLOWED.mkdir(parents=True, exist_ok=True)
    (ALLOWED / args.name).write_text(json.dumps(vars(args), indent=1))
    print("allowed once:", args.name)


if __name__ == "__main__":
    main()
