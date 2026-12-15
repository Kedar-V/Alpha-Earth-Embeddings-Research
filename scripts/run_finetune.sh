#!/usr/bin/env bash
# Stage 2 of two-stage training: fine-tune a stage-1 model (scripts/run_target_transfer.sh / train-full) on a balanced
# set of target val tiles, then score the fine-tuned model on the test split of one or more cohorts (+ GHSL).
#
# Resumable: rerun with the same RUN_DIR. The fine-tune set is frozen (reused if identical), fine-tuning resumes from
# checkpoints/last.pt and is skipped once DONE_finetune exists; target-eval reuses per-region predictions.
#
# Usage: [SET_NAME=val_bal] [SET_CAP=N] [EVAL_COHORTS="c1 c2"] [MODEL_NAME=name] \
#        scripts/run_finetune.sh <run_dir> <base_model.pt> <finetune_cohort> [extra finetune args...]
#   SET_NAME      fine-tune set name (default val_bal: all val tiles, res/nres balanced per region)
#   SET_CAP       optional cap on tiles per region and class
#   SET_ARGS      extra finetune-set flags, e.g. "--source pool --frac 0.1" (leak-safe block sampling is the default)
#   EVAL_COHORTS  cohorts to score (default: the fine-tune cohort). The fine-tune cohort's val split is in-sample,
#                 so it is scored without a decision offset; other cohorts get --tune-offset on their own val.
#   MODEL_NAME    if set, model.pt is registered as pipeline_data/models/<MODEL_NAME>/
#   e.g. EVAL_COHORTS="target_IND_v1 target_AFRICA_v1" MODEL_NAME=us_fp_ft_IND \
#        scripts/run_finetune.sh outputs/clean_pipeline/finetune/us_fp_ft_IND \
#        pipeline_data/models/us_footprint_2way_tile_balance/model.pt target_IND_v1 --epochs 5 --lr 1e-4
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_DIR=$(realpath -m "${1:?run dir}")
BASE=$(realpath "${2:?base model.pt}")
COHORT=${3:?fine-tune cohort, e.g. target_IND_v1}
shift 3
SET_NAME=${SET_NAME:-val_bal}
EVAL_COHORTS=${EVAL_COHORTS:-$COHORT}
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CLI=(.venv/bin/python -m ae_landuse.cli)
mkdir -p "$RUN_DIR"
log() { echo "$(date -Is) $*" >> "$RUN_DIR/driver.log"; }
log "driver start base=$BASE cohort=$COHORT set=$SET_NAME eval=[$EVAL_COHORTS] args=$*"

log "stage=finetune-set $COHORT/$SET_NAME"
"${CLI[@]}" finetune-set --cohort "$COHORT" --name "$SET_NAME" ${SET_CAP:+--per-region-class-cap "$SET_CAP"} ${SET_ARGS:-} \
  >> "$RUN_DIR/driver.log" 2>&1

if [[ ! -f "$RUN_DIR/DONE_finetune" ]]; then
  log "stage=finetune"
  "${CLI[@]}" finetune --base-model "$BASE" --cohort "$COHORT" --set-name "$SET_NAME" --run-dir "$RUN_DIR" "$@" \
    >> "$RUN_DIR/finetune_ddp.out" 2>&1
else
  log "stage=finetune skipped (DONE_finetune present)"
fi

if [[ -n "${MODEL_NAME:-}" ]]; then
  log "stage=register-model $MODEL_NAME"
  "${CLI[@]}" register-model --model "$RUN_DIR/model.pt" --name "$MODEL_NAME" \
    --note "stage 2: fine-tuned on $COHORT/$SET_NAME from $BASE" >> "$RUN_DIR/driver.log" 2>&1
fi

for c in $EVAL_COHORTS; do
  sfx="_${c#target_}"
  off=$([[ "$c" == "$COHORT" ]] && echo "" || echo "--tune-offset")
  log "stage=target-eval $c -> target_eval$sfx ${off:-(no offset: val is in-sample)}"
  "${CLI[@]}" target-eval --model "$RUN_DIR/model.pt" --cohort "$c" $off \
    --run-dir "$RUN_DIR/target_eval$sfx" >> "$RUN_DIR/target_eval$sfx.out" 2>&1
done
log "driver done"
