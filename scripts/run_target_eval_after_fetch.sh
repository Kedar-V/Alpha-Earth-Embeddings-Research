#!/usr/bin/env bash
# Wait for a chip fetch run to finish, then build the frozen target cohort, its features, and score a model on it.
# Usage: scripts/run_target_eval_after_fetch.sh <fetch_run_dir> <regions spec> <model.pt> <eval_run_dir>
#   e.g. scripts/run_target_eval_after_fetch.sh outputs/clean_pipeline/fetch_africa_chips/<ts> AFRICA <run>/model.pt <run>/target_eval_AFRICA
set -euo pipefail
cd "$(dirname "$0")/.."
FETCH=$(realpath "${1:?fetch run dir}"); SPEC=${2:?regions spec}; MODEL=$(realpath "${3:?model}"); OUT=$(realpath -m "${4:?eval run dir}")
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CLI=(.venv/bin/python -m ae_landuse.cli)
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" >> "$OUT/driver.log"; }
log "waiting for $FETCH/DONE"
until [[ -f "$FETCH/DONE" ]]; do
  [[ -f "$FETCH/FAILED" ]] && { log "fetch FAILED; waiting for a relaunch to clear it"; }
  sleep 60
done
log "stage=target-cohort ($SPEC)"
"${CLI[@]}" target-cohort --regions "$SPEC" >> "$OUT/driver.log" 2>&1
COHORT="target_${SPEC//,/-}_v1"
log "stage=target-features ($COHORT)"
"${CLI[@]}" target-features --cohort "$COHORT" --workers 8 --ring-threads 2 >> "$OUT/driver.log" 2>&1
log "stage=target-eval"
"${CLI[@]}" target-eval --model "$MODEL" --cohort "$COHORT" --run-dir "$OUT" --tune-offset >> "$OUT/target_eval.out" 2>&1
log "done"
