#!/bin/bash
set -uo pipefail
source ~/projects/compute/nscc/nscc.sh
REPO='$HOME/scratch/genpoint3d'

copy_run_curves() {
  local dest; mkdir -p "$(dirname "$0")/../runs"; dest=$(cd "$(dirname "$0")/../runs" && pwd)
  on_nscc "cd $REPO/outputs && tar cf - */log.json" | tar xf - -C "$dest"
  for d in "$dest"/*/; do
    [ -f "$d/log.json" ] || continue
    mv -f "$d/log.json" "$dest/$(basename "$d").json"
    rmdir "$d"
  done
  ls -la "$dest"/*.json
}

case "${1:-}" in
  pull) on_nscc "cd $REPO && git pull" ;;
  logs) copy_run_curves ;;
  "") echo "usage: $0 '<command>' | pull | logs" >&2; exit 2 ;;
  *) on_nscc "$@" ;;
esac
