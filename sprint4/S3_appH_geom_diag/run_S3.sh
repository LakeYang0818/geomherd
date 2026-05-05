#!/usr/bin/env bash
# Sprint 4 S3 — App H geometry diagnostics. Idempotent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_4/S3_appH_geom_diag"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[S3] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[S3] starting App H geometry diagnostics at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint4/S3_appH_geom_diag/run_S3.py" \
  --sprint2-root "${REPO_ROOT}/MAGeomHerd/results/sprint_2" \
  --cws-closed-run "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[S3] complete at $(date -u +%FT%TZ)"
