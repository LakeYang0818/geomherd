#!/usr/bin/env bash
# T3.2 V_eff baselines — idempotent runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_3/T3_2_veff_baselines"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[T3.2] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[T3.2] starting V_eff baselines at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint3/T3_2_veff_baselines/run_T3_2.py" \
  --closed-run-dir "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  --t-w 120 \
  --h 10 \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[T3.2] complete at $(date -u +%FT%TZ)"
