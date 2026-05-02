#!/usr/bin/env bash
# T3.5 AFR-3 vs ORC — idempotent runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/results/sprint_3/T3_5_afr3_vs_orc"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[T3.5] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[T3.5] starting AFR-3 vs ORC at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint3/T3_5_afr3_vs_orc/run_T3_5.py" \
  --closed-run-dir "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[T3.5] complete at $(date -u +%FT%TZ)"
