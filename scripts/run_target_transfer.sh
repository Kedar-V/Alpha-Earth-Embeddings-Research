#!/usr/bin/env bash
# Source-trained (default: all 10 US regions) 2-way ViT+S2+rings with DDP and early stopping on a frozen
# target-domain val split, then headline scoring on the test split of one or more cohorts (+ GHSL on the same IDs).
#
# Resumable: rerun with the same RUN_DIR. Training resumes from checkpoints/last.pt (if the config matches)
# and is skipped once DONE_train exists; target-eval reuses per-region predictions in RUN_DIR/target_eval*.
#
# Usage: [LEVEL=tile|footprint] [EVAL_COHORTS="c1 c2"] [MODEL_NAME=name] \
#        scripts/run_target_transfer.sh <run_dir> <es_cohort> [extra train-full args...]
#   LEVEL         tile (default) or footprint (per-building S2 + building patch masks)
#   EVAL_COHORTS  cohorts to score after training (default: the early-stopping cohort)
#   MODEL_NAME    if set, model.pt is registered as pipeline_data/models/<MODEL_NAME>/
#   EVAL_ARGS     extra target-eval args, e.g. "--tta-years 2022,2023,2025"
#   e.g. LEVEL=footprint EVAL_COHORTS="target_IND_v1 target_AFRICA_v1" MODEL_NAME=us_footprint_2way_tile_balance \
#        scripts/run_target_transfer.sh outputs/clean_pipeline/target_transfer/US_fp_es target_IND_v1 --batch-size 256
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_DIR=$(realpath -m "${1:?run dir}")
COHORT=${2:?cohort name or dir, e.g. target_IND_v1}
shift 2
LEVEL=${LEVEL:-tile}
EVAL_COHORTS=${EVAL_COHORTS:-$COHORT}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CLI=(.venv/bin/python -m ae_landuse.cli)
mkdir -p "$RUN_DIR"
log() { echo "$(date -Is) $*" >> "$RUN_DIR/driver.log"; }
log "driver start level=$LEVEL gpus=$GPUS es_cohort=$COHORT eval=[$EVAL_COHORTS] args=$*"

for c in $(echo "$COHORT $EVAL_COHORTS" | tr ' ' '\n' | sort -u); do
  log "stage=target-features $c ($LEVEL)"
  "${CLI[@]}" target-features --cohort "$c" --level "$LEVEL" --workers "${FEAT_WORKERS:-6}" >> "$RUN_DIR/driver.log" 2>&1  # no-op when cached
done

if [[ ! -f "$RUN_DIR/DONE_train" ]]; then
  log "stage=train-full"
  "${CLI[@]}" train-full --level "$LEVEL" --target-cohort "$COHORT" --gpus "$GPUS" --run-dir "$RUN_DIR" "$@" >> "$RUN_DIR/train_ddp.out" 2>&1
else
  log "stage=train-full skipped (DONE_train present)"
fi

if [[ -n "${MODEL_NAME:-}" ]]; then
  log "stage=register-model $MODEL_NAME"
  "${CLI[@]}" register-model --model "$RUN_DIR/model.pt" --name "$MODEL_NAME" --note "early stopping on $COHORT val" >> "$RUN_DIR/driver.log" 2>&1
fi

for c in $EVAL_COHORTS; do
  sfx=$([[ "$c" == "$COHORT" ]] && echo "" || echo "_${c#target_}")
  log "stage=target-eval $c -> target_eval$sfx"
  "${CLI[@]}" target-eval --model "$RUN_DIR/model.pt" --cohort "$c" --gpus "$GPUS" --tune-offset ${EVAL_ARGS:-} \
    --run-dir "$RUN_DIR/target_eval$sfx" >> "$RUN_DIR/target_eval$sfx.out" 2>&1
done
log "driver done"
