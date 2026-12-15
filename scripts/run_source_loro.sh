#!/usr/bin/env bash
# Within-source leave-one-region-out (LORO) for stage-1 training, e.g. the 10 US regions. For every region R:
#   1. train-full   on all other source regions (own normalisation + train cache per fold: R never enters training),
#                   early stopping on the VAL split of R only (2 km blocks of a cohort built from the source tiles)
#   2. target-eval  on region R (+ GHSL on the same tiles); headline = R's TEST split (never used for selection)
# then loro-report pools the held-out predictions of all folds (report/ = test split, the headline).
# Observable: <loro_dir>/{job.log, progress.json, RUNNING|DONE|FAILED, job.pid}; per fold <loro_dir>/fold_<R>/.
# Resumable: rerun with the same dir; finished folds/stages are skipped.
#
# Usage: [LEVEL=tile|footprint] [EPOCHS=30 (max)] [SHARE_CALIB=1] \
#        scripts/run_source_loro.sh <loro_dir> <cohort> <source_prep_dir> [extra train-full args...]
set -uo pipefail
cd "$(dirname "$0")/.."
LD=$(realpath -m "${1:?loro dir}")
COHORT=${2:?cohort built from the source tiles, e.g. target_USA_v1}
PREP=$(realpath "${3:?source preprocessing run dir}")
shift 3
LEVEL=${LEVEL:-tile}
EPOCHS=${EPOCHS:-30}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CLI=(.venv/bin/python -m ae_landuse.cli)
mkdir -p "$LD"
echo $$ > "$LD/job.pid"
rm -f "$LD/DONE" "$LD/FAILED"
date -Is > "$LD/RUNNING"
log() { echo "$(date -Is) $*" | tee -a "$LD/job.log"; }
REGIONS=$(.venv/bin/python -c "import json,sys; sys.path.insert(0,'src')
from ae_landuse.config import PathsConfig; from ae_landuse.eval.target_cohort import cohorts_root
print(' '.join(json.load(open(cohorts_root(PathsConfig().resolved()) / '$COHORT' / 'meta.json'))['spec']['regions']))")
total=$(echo $REGIONS | wc -w)
prog() {
  printf '{"status":"%s","stage":"%s","completed":%d,"total":%d,"updated_at":"%s"}\n' "$1" "$2" "$3" "$total" "$(date -Is)" \
    > "$LD/progress.tmp" && mv "$LD/progress.tmp" "$LD/progress.json"
}
fail() { log "FAILED $1"; prog failed "$1" "$i"; rm -f "$LD/RUNNING"; date -Is > "$LD/FAILED"; exit 1; }
log "target-features $COHORT ($LEVEL; cached)"
# footprint level on a source-tile cohort: building features come from the same footprint prep run used for training
"${CLI[@]}" target-features --cohort "$COHORT" --level "$LEVEL" --workers "${FEAT_WORKERS:-4}" \
  $([[ "$LEVEL" == footprint ]] && echo --footprint-from-prep "$PREP") >> "$LD/features.out" 2>&1 \
  || { echo "$(date -Is) FAILED target-features (see $LD/features.out)" >> "$LD/job.log"; rm -f "$LD/RUNNING"; date -Is > "$LD/FAILED"; exit 1; }
log "source LORO start cohort=$COHORT prep=$PREP level=$LEVEL epochs=$EPOCHS folds=$total args=$*"
i=0
for R in $REGIONS; do
  FD="$LD/fold_$R"
  mkdir -p "$FD"
  if [[ -f "$FD/target_eval/DONE" ]]; then i=$((i + 1)); log "fold $R done already"; continue; fi
  prog running "fold_$R" $i
  SRC=$(echo $REGIONS | tr ' ' '\n' | grep -vx "$R" | paste -sd,)
  if [[ ! -f "$FD/DONE_train" ]]; then
    log "fold $R: train-full on [$SRC], max $EPOCHS epochs, early stopping on $R val"
    "${CLI[@]}" train-full --level "$LEVEL" --source-regions "$SRC" --source-prep-dir "$PREP" --epochs "$EPOCHS" \
      --target-cohort "$COHORT" --target-regions "$R" \
      --gpus "$GPUS" --run-dir "$FD" "$@" >> "$FD/train_ddp.out" 2>&1 || fail "fold_$R train-full (see $FD/train_ddp.out)"
  fi
  log "fold $R: target-eval on held-out $R"
  "${CLI[@]}" target-eval --model "$FD/model.pt" --cohort "$COHORT" --regions "$R" --gpus "$GPUS" --run-dir "$FD/target_eval" \
    >> "$FD/target_eval.out" 2>&1 || fail "fold_$R target-eval (see $FD/target_eval.out)"
  grep -a "\[test\]" "$FD/target_eval/job.log" | sed "s/.*\[report\] /  $R held-out /" | tee -a "$LD/job.log" > /dev/null
  i=$((i + 1))
done
prog running report $i
log "loro-report"
"${CLI[@]}" loro-report --loro-dir "$LD" --cohort "$COHORT" ${SHARE_CALIB:+--share-calib} >> "$LD/report.out" 2>&1 \
  || fail "loro-report (see $LD/report.out)"
grep -a "\[report" "$LD/job_report${SHARE_CALIB:+_share_calib}.log" | sed 's/.*\] \[/[/' | tee -a "$LD/job.log" > /dev/null
prog done all $i
rm -f "$LD/RUNNING"; date -Is > "$LD/DONE"
log "source LORO done"
