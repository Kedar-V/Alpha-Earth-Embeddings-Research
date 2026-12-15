#!/usr/bin/env bash
# City-level k-fold joint training over several cohorts (e.g. USA + India + Africa). For every fold i of <root>/folds.json
# (written by `joint-folds`):
#   1. train-joint  one model from scratch on every tile of all in-fold cities (all cohorts, natural tile counts),
#                   early stopping on the VAL split of fold i's held-out cities
#   2. target-eval  per cohort on fold i's held-out cities of that cohort (+ GHSL on the same tiles); TEST = headline
# then joint-report pools all folds' held-out predictions (report/<cohort>/, report/all/, report/by_region.csv).
# Observable: <root>/{job.log, progress.json, RUNNING|DONE|FAILED, job.pid}; per fold <root>/fold_XX/.
# Resumable: rerun with the same root; finished folds/stages are skipped (train-joint also resumes from last.pt).
#
# Usage: [FOLDS="0 1 ..."] scripts/run_joint_kfold.sh <root> [extra train-joint args...]
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(realpath -m "${1:?k-fold root holding folds.json}")
shift 1
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CLI=(.venv/bin/python -m ae_landuse.cli)
[[ -f "$ROOT/folds.json" ]] || { echo "no $ROOT/folds.json (run joint-folds first)"; exit 1; }
echo $$ > "$ROOT/job.pid"
rm -f "$ROOT/DONE" "$ROOT/FAILED"
date -Is > "$ROOT/RUNNING"
log() { echo "$(date -Is) $*" | tee -a "$ROOT/job.log"; }
K=$(.venv/bin/python -c "import json; print(json.load(open('$ROOT/folds.json'))['k'])")
COHORTS=$(.venv/bin/python -c "import json; print(' '.join(json.load(open('$ROOT/folds.json'))['cohorts']))")
FOLDS=${FOLDS:-$(seq 0 $((K - 1)))}
total=$(echo $FOLDS | wc -w)
prog() {
  printf '{"status":"%s","stage":"%s","completed":%d,"total":%d,"updated_at":"%s"}\n' "$1" "$2" "$3" "$total" "$(date -Is)" \
    > "$ROOT/progress.tmp" && mv "$ROOT/progress.tmp" "$ROOT/progress.json"
}
fail() { log "FAILED $1"; prog failed "$1" "$n"; rm -f "$ROOT/RUNNING"; date -Is > "$ROOT/FAILED"; exit 1; }
# held-out cities of fold $1 that belong to cohort $2 (comma-separated; empty if none)
heldout_in() {
  .venv/bin/python -c "import json,sys; sys.path.insert(0,'src')
from ae_landuse.config import PathsConfig; from ae_landuse.eval.target_cohort import cohorts_root
regs=set(json.load(open(cohorts_root(PathsConfig().resolved()) / '$2' / 'meta.json'))['spec']['regions'])
print(','.join(r for r in json.load(open('$ROOT/folds.json'))['folds'][$1] if r in regs))"
}
log "joint k-fold start k=$K folds=[$FOLDS] cohorts=[$COHORTS] gpus=$GPUS args=$*"
n=0
for i in $FOLDS; do
  FD="$ROOT/$(printf 'fold_%02d' "$i")"
  mkdir -p "$FD"
  prog running "$(basename "$FD")" $n
  if [[ ! -f "$FD/DONE_train" ]]; then
    log "fold $i: train-joint (held out: $(.venv/bin/python -c "import json; print(', '.join(json.load(open('$ROOT/folds.json'))['folds'][$i]))"))"
    "${CLI[@]}" train-joint --root "$ROOT" --fold "$i" --gpus "$GPUS" "$@" >> "$FD/train_ddp.out" 2>&1 \
      || fail "fold_$i train-joint (see $FD/train_ddp.out)"
  fi
  for C in $COHORTS; do
    R=$(heldout_in "$i" "$C")
    [[ -z "$R" ]] && continue
    ED="$FD/target_eval_$C"
    if [[ -f "$ED/DONE" ]]; then log "fold $i: target-eval $C done already"; continue; fi
    log "fold $i: target-eval $C on held-out $R"
    "${CLI[@]}" target-eval --model "$FD/model.pt" --cohort "$C" --regions "$R" --gpus "$GPUS" --run-dir "$ED" \
      >> "$FD/target_eval_$C.out" 2>&1 || fail "fold_$i target-eval $C (see $FD/target_eval_$C.out)"
    grep -a "\[test\]" "$ED/job.log" | sed "s/.*\[report\] /  fold $i $C held-out /" | tee -a "$ROOT/job.log" > /dev/null
  done
  n=$((n + 1))
done
if [[ "$total" -lt "$K" ]]; then
  prog done "folds [$FOLDS]" $n; rm -f "$ROOT/RUNNING"; log "subset of folds done (no report)"; exit 0
fi
prog running report $n
log "joint-report"
"${CLI[@]}" joint-report --root "$ROOT" >> "$ROOT/report.out" 2>&1 || fail "joint-report (see $ROOT/report.out)"
grep -a "\[report " "$ROOT/job_report.log" | sed 's/.*\] \[/[/' | tee -a "$ROOT/job.log" > /dev/null
prog done all $n
rm -f "$ROOT/RUNNING"; date -Is > "$ROOT/DONE"
log "joint k-fold done"
