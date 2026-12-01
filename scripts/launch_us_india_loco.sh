#!/usr/bin/env bash
set -euo pipefail
cd /home/kv133/Alpha-Earth-Embeddings-Research
TS=$(date -u +%Y%m%d_%H%M%S)
RUN="outputs/us_india_loco_rings_s2_vit/${TS}"
mkdir -p "${RUN}"
ln -sfn "${TS}" outputs/us_india_loco_rings_s2_vit/latest
nohup .venv/bin/python -u scripts/run_us_india_loco_rings_s2_vit.py \
  --run-dir "${RUN}" --only all \
  > "${RUN}/stdout.log" 2>&1 &
PID=$!
echo "${PID}" > "${RUN}/launch.pid"
echo "PID=${PID}"
echo "RUN=${RUN}"
sleep 2
head -40 "${RUN}/stdout.log" || true
