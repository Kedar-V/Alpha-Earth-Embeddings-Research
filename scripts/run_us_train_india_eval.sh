#!/usr/bin/env bash
# Train the US tile/2way/tile_balance ViT+S2+rings model with DDP, then re-score India zero-shot.
# Resumable: rerun with the same RUN_DIR. Training is skipped once DONE_train exists and otherwise
# resumes from us_full_last.pt (if the config matches); the eval reuses per-city outputs in EVAL_DIR.
#
# Usage: scripts/run_us_train_india_eval.sh <batch_size> <run_dir> <eval_reuse_from> [eval_run_dir]
set -euo pipefail
cd "$(dirname "$0")/.."

BS=${1:?batch size}
RUN_DIR=$(realpath -m "${2:?run dir}")
REUSE_FROM=$(realpath "${3:?eval run dir whose features/GHSL preds to reuse}")
EVAL_DIR=${4:-}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}

export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$RUN_DIR"
echo "$(date -Is) driver start bs=$BS gpus=$GPUS run=$RUN_DIR" >> "$RUN_DIR/driver.log"

if [[ ! -f "$RUN_DIR/DONE_train" ]]; then
  echo "$(date -Is) stage=train (torchrun x$GPUS)" >> "$RUN_DIR/driver.log"
  .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
    loco_us_to_india.py --ddp-train --run-dir "$RUN_DIR" --batch-size "$BS" >> "$RUN_DIR/train_ddp.out" 2>&1
else
  echo "$(date -Is) stage=train skipped (DONE_train present)" >> "$RUN_DIR/driver.log"
fi

echo "$(date -Is) stage=india_eval" >> "$RUN_DIR/driver.log"
EVAL_ARGS=(--model "$RUN_DIR/us_full_model.pt" --reuse-from "$REUSE_FROM" --gpus "$GPUS")
[[ -n "$EVAL_DIR" ]] && EVAL_ARGS+=(--run-dir "$EVAL_DIR")
.venv/bin/python scripts/eval_india_zero_shot.py "${EVAL_ARGS[@]}" >> "$RUN_DIR/india_eval.out" 2>&1
echo "$(date -Is) driver done; eval dir = $(readlink -f outputs/clean_pipeline/india_zero_shot_eval/latest)" >> "$RUN_DIR/driver.log"
