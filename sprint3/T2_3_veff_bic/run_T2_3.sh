#!/usr/bin/env bash
# T2.3 V_eff window-length BIC sweep — idempotent runner.
#
# Re-running after success is a no-op: detects results/sprint_3/T2_3_veff_bic/summary.json
# and exits 0. Force a re-run by deleting that file or passing FORCE=1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/results/sprint_3/T2_3_veff_bic"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[T2.3] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[T2.3] starting V_eff BIC sweep at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint3/T2_3_veff_bic/run_T2_3.py" \
  --closed-run-dir "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[T2.3] complete at $(date -u +%FT%TZ)"
