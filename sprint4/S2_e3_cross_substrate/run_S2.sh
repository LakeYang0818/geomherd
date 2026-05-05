#!/usr/bin/env bash
# Sprint 4 S2 — cross-substrate forecasting. Idempotent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_4/S2_e3_cross_substrate"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[S2] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[S2] starting cross-substrate forecasting at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint4/S2_e3_cross_substrate/run_S2.py" \
  --sprint2-root "${REPO_ROOT}/MAGeomHerd/results/sprint_2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[S2] complete at $(date -u +%FT%TZ)"
