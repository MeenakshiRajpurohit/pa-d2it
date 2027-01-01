#!/usr/bin/env bash
# Usage: bash run_all.sh smoke   (quick test)   or   bash run_all.sh full
# Runs every experiment whose dataset folder exists, one after the other. Safe to run again: finished work is kept.
set -euo pipefail
MODE=${1:-}
case "$MODE" in smoke) export SOTA_SMOKE=1;; full) unset SOTA_SMOKE;; *) echo "Say smoke or full"; exit 2;; esac
cd "$(dirname "$0")"
PY=${PY:-$HOME/sota_env/bin/python}
export NUIM_ROOT=${NUIM_ROOT:-$HOME/nuimages} COCO_ROOT=${COCO_ROOT:-$HOME/coco} CITY_ROOT=${CITY_ROOT:-$HOME/cityscapes}
LOGS=${SOTA_OUT:-$HOME/sota_out}/logs; mkdir -p "$LOGS"
failed=()
run() {  # experiment, dataset, folder that must exist
  local name="exp$1_$2_$MODE"
  if [ ! -d "$3" ]; then echo "SKIPPED $name: no folder $3"; return; fi
  echo "START   $name $(date)   log: $LOGS/$name.log"
  if EXP=$1 SOTA_DATA=$2 "$PY" sota_compare.py >> "$LOGS/$name.log" 2>&1; then echo "DONE    $name $(date)"
  else echo "FAILED  $name, last lines:"; tail -n 15 "$LOGS/$name.log"; failed+=("$name"); fi
}
run 1 nuimages   "$NUIM_ROOT/samples"
run 2 coco       "$COCO_ROOT/train2017"
run 2 nuimages   "$NUIM_ROOT/samples"
run 2 cityscapes "$CITY_ROOT/leftImg8bit"
if [ ${#failed[@]} -gt 0 ]; then echo "Failed: ${failed[*]}"; exit 1; fi
