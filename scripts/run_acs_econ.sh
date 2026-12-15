#!/usr/bin/env bash
# Stage 1: download ACS 2014-2018 tract income for the US cohort cities (resumable).
# Stage 2: rerun joint-econ on a k-fold run with RWI, GDP pc, HDI (cached values reused) + the US-only acs_income.
# Usage: scripts/run_acs_econ.sh <kfold_root>
# Writes <kfold_root>/acs_econ/{job.log,progress.json,RUNNING|DONE|FAILED}; downloads under raw/econ/acs2018.
set -uo pipefail
ROOT=$1
E=/scratch/kv133/ae_landuse/pipeline_data/raw/econ
ACS=$E/acs2018
RUN=$ROOT/acs_econ
mkdir -p "$RUN"
export AE_LANDUSE_DATA_ROOT=/scratch/kv133/ae_landuse/pipeline_data AE_LANDUSE_EMBEDDING=olmoearth PYTHONPATH=src
rm -f "$RUN/DONE" "$RUN/FAILED"; touch "$RUN/RUNNING"
log() { echo "$(date '+%Y-%m-%dT%H:%M:%S') $*" | tee -a "$RUN/job.log"; }
prog() { printf '{"status": "%s", "stage": "%s", "completed": %s, "total": 2, "updated_at": "%s"}\n' \
  "$1" "$2" "$3" "$(date '+%Y-%m-%dT%H:%M:%S')" > "$RUN/progress.tmp" && mv "$RUN/progress.tmp" "$RUN/progress.json"; }
fail() { log "FAILED: $*"; prog failed "$1" 0; rm -f "$RUN/RUNNING"; touch "$RUN/FAILED"; exit 1; }

prog running fetch_acs 0
if [ ! -f "$ACS/DONE" ]; then
  log "stage 1/2: fetch ACS tract income -> $ACS (detail: $ACS/progress.json)"
  .venv/bin/python -W ignore scripts/fetch_acs_income.py "$ACS" target_USA_v1 >> "$RUN/job.log" 2>&1 || fail fetch_acs
else
  log "stage 1/2: ACS already downloaded ($ACS/DONE)"
fi
prog running joint_econ 1
log "stage 2/2: joint-econ (rwi, gdppc, hdi cached; acs_income new)"
.venv/bin/python -W ignore -m ae_landuse.cli joint-econ --root "$ROOT" --rwi-dir "$E/rwi" \
  --gdppc "$E/gee_kummu/gdppc_merged.tif" --hdi "$E/gee_kummu/hdi_merged.tif" \
  --acs-tracts "$ACS/tracts_income.parquet" >> "$RUN/job.log" 2>&1 || fail joint_econ
[ -f "$ROOT/report/econ/acs_income/summary.json" ] || fail missing_summary
prog completed done 2
rm -f "$RUN/RUNNING"; touch "$RUN/DONE"
log "DONE: $ROOT/report/econ/acs_income"
