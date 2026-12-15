#!/usr/bin/env bash
# Two-stage training, stage 2 for several target cohorts in sequence: one fine-tuned model per cohort, each scored on
# every cohort in EVAL_COHORTS (cross-domain matrix). Observable: <chain_dir>/{job.log, progress.json,
# RUNNING|DONE|FAILED, job.pid}; per-run state lives in <chain_dir>/ft_<cohort>/ (see scripts/run_finetune.sh).
# Resumable: rerun with the same chain dir; finished runs are skipped stage by stage.
#
# Usage: [EVAL_COHORTS="target_IND_v1 target_AFRICA_v1"] [NAME_PREFIX=us_fp] [SET_NAME=..] [SET_ARGS=".."] \
#        scripts/run_finetune_chain.sh <chain_dir> <base_model.pt> "<cohort1> <cohort2>" [extra finetune args...]
set -uo pipefail
cd "$(dirname "$0")/.."
CH=$(realpath -m "${1:?chain dir}")
BASE=$(realpath "${2:?base model.pt}")
COHORTS=${3:?space-separated fine-tune cohorts}
shift 3
EVAL_COHORTS=${EVAL_COHORTS:-$COHORTS}
NAME_PREFIX=${NAME_PREFIX:-}
mkdir -p "$CH"
echo $$ > "$CH/job.pid"
rm -f "$CH/DONE" "$CH/FAILED"
date -Is > "$CH/RUNNING"
log() { echo "$(date -Is) $*" | tee -a "$CH/job.log"; }
total=$(echo $COHORTS | wc -w)
prog() {  # stage completed
  printf '{"status":"%s","stage":"%s","completed":%d,"total":%d,"updated_at":"%s"}\n' "$1" "$2" "$3" "$total" "$(date -Is)" \
    > "$CH/progress.tmp" && mv "$CH/progress.tmp" "$CH/progress.json"
}
log "chain start base=$BASE cohorts=[$COHORTS] eval=[$EVAL_COHORTS] args=$*"
i=0
for c in $COHORTS; do
  run="ft_${c#target_}"
  prog running "$run" $i
  log "start $run"
  if ! SET_NAME="${SET_NAME:-val_bal}" SET_ARGS="${SET_ARGS:-}" EVAL_COHORTS="$EVAL_COHORTS" MODEL_NAME="${NAME_PREFIX:+${NAME_PREFIX}_ft_${SET_NAME:-val_bal}_${c#target_}}" \
       scripts/run_finetune.sh "$CH/$run" "$BASE" "$c" "$@"; then
    log "FAILED $run (see $CH/$run/driver.log, finetune_ddp.out)"
    prog failed "$run" $i
    rm -f "$CH/RUNNING"; date -Is > "$CH/FAILED"
    exit 1
  fi
  i=$((i + 1))
  log "done $run"
done
prog done all $i
rm -f "$CH/RUNNING"; date -Is > "$CH/DONE"
log "chain done"
