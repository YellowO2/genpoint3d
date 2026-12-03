#!/bin/bash
set -uo pipefail
REPO='$HOME/scratch/genpoint3d'
JUMP_HOST=$(ssh -G nscc-jump | awk '/^hostname /{print $2}')

on_nscc() {
  local err; err=$(mktemp)
  for try in 1 2 3 4 5; do
    ssh -o BatchMode=yes -o ConnectTimeout=15 nscc "$@" 2>"$err"; local code=$?
    if [ $code -ne 255 ]; then cat "$err" >&2; rm -f "$err"; return $code; fi
    echo "ssh failed (try $try): $(tail -1 "$err")" >&2
    if ! nc -z -G 5 $JUMP_HOST 22 2>/dev/null; then echo "VPN_DOWN" >&2; rm -f "$err"; return 2; fi
    sleep 20
  done
  rm -f "$err"; echo "SSH_FAIL_5" >&2; return 1
}

copy_run_curves() {
  local dest; dest=$(cd "$(dirname "$0")/../runs" && pwd)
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
