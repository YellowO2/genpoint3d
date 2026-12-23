import json
from datetime import datetime, timezone
from pathlib import Path

AWAY_AFTER = 40

sessions = Path.home() / ".claude/projects/-Users-huangyuxuan-projects-genpoint3d"
newest = max(sessions.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
last = None
for line in newest.open():
    entry = json.loads(line)
    origin = entry.get("origin") or entry.get("attachment", {}).get("origin") or {}
    if origin.get("kind") == "human":
        last = entry["timestamp"]
quiet = (datetime.now(timezone.utc) - datetime.fromisoformat(last.replace("Z", "+00:00"))).total_seconds() / 60
print(f"last message from the user {quiet:.0f} min ago: {'the orchestrator leads' if quiet > AWAY_AFTER else 'the user leads'}")
