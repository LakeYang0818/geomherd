#!/usr/bin/env bash
# T2.4 CCK regression decision rule — idempotent runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/results/sprint_3/T2_4_cck_regression"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[T2.4] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[T2.4] starting CCK regression at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint3/T2_4_cck_regression/run_T2_4.py" \
  --closed-run-dir "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[T2.4] complete at $(date -u +%FT%TZ)"
