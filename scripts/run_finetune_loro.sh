#!/usr/bin/env bash
# Leave-one-region-out (LORO) test of two-stage training on one target cohort. For every region R of the cohort:
#   1. finetune-set   val_bal_loro_<R>: the cohort val split of all regions except R, res/nres balanced per region
#   2. finetune       stage 2 from <base_model.pt> on that set (fixed epochs, no early stopping)
#   3. target-eval    on region R only (never seen by this fold; no decision offset: no labels from R are used)
# then loro-report pools the held-out predictions of all folds (+ the zero-shot stage-1 model and GHSL on the same
# tiles). Observable: <loro_dir>/{job.log, progress.json, RUNNING|DONE|FAILED, job.pid}; each fold keeps its own
# run state in <loro_dir>/fold_<R>/. Resumable: rerun with the same dir; finished folds/stages are skipped.
#
# Usage: [ZERO_SHOT_EVAL_DIR=<target_eval dir of base model>] [SHARE_CALIB=1 (label-free per-region threshold report)] \
#        [EVAL_ARGS="--tta-years 2022,2023,2025" (extra target-eval args)] \
#        scripts/run_finetune_loro.sh <loro_dir> <base_model.pt> <cohort> [extra finetune args...]
set -uo pipefail
cd "$(dirname "$0")/.."
LD=$(realpath -m "${1:?loro dir}")
BASE=$(realpath "${2:?base model.pt}")
COHORT=${3:?cohort, e.g. target_IND_v1}
shift 3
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
log "LORO start cohort=$COHORT base=$BASE folds=$total args=$*"
i=0
for R in $REGIONS; do
  FD="$LD/fold_$R"
  mkdir -p "$FD"
  if [[ -f "$FD/target_eval/DONE" ]]; then i=$((i + 1)); log "fold $R done already"; continue; fi
  prog running "fold_$R" $i
  log "fold $R: finetune-set"
  "${CLI[@]}" finetune-set --cohort "$COHORT" --name "val_bal_loro_$R" --exclude-regions "$R" >> "$FD/driver.log" 2>&1 \
    || fail "fold_$R finetune-set (see $FD/driver.log)"
  if [[ ! -f "$FD/DONE_finetune" ]]; then
    log "fold $R: finetune"
    "${CLI[@]}" finetune --base-model "$BASE" --cohort "$COHORT" --set-name "val_bal_loro_$R" --run-dir "$FD" "$@" \
      >> "$FD/finetune_ddp.out" 2>&1 || fail "fold_$R finetune (see $FD/finetune_ddp.out)"
  fi
  log "fold $R: target-eval on held-out $R"
  "${CLI[@]}" target-eval --model "$FD/model.pt" --cohort "$COHORT" --regions "$R" --run-dir "$FD/target_eval" ${EVAL_ARGS:-} \
    >> "$FD/target_eval.out" 2>&1 || fail "fold_$R target-eval (see $FD/target_eval.out)"
  grep -a "\[test\]" "$FD/target_eval/job.log" | sed "s/.*\[report\] /  $R held-out /" | tee -a "$LD/job.log" > /dev/null
  i=$((i + 1))
done
prog running report $i
log "loro-report"
"${CLI[@]}" loro-report --loro-dir "$LD" --cohort "$COHORT" ${ZERO_SHOT_EVAL_DIR:+--zero-shot-eval-dir "$ZERO_SHOT_EVAL_DIR"} ${SHARE_CALIB:+--share-calib} \
  >> "$LD/report.out" 2>&1 || fail "loro-report (see $LD/report.out)"
grep -a "\[report" "$LD/job_report${SHARE_CALIB:+_share_calib}.log" | sed 's/.*\] \[/[/' | tee -a "$LD/job.log" > /dev/null
prog done all $i
rm -f "$LD/RUNNING"; date -Is > "$LD/DONE"
log "LORO done"
