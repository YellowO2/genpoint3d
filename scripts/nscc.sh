#!/bin/bash
set -uo pipefail
source ~/projects/compute/nscc/nscc.sh
REPO='$HOME/scratch/genpoint3d'

case "${1:-}" in
  pull) on_nscc "cd $REPO && git pull" ;;
  "") echo "usage: $0 '<command>' | pull" >&2; exit 2 ;;
  *) on_nscc "$@" ;;
esac
