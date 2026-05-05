#!/usr/bin/env bash
# T3.3 firing-time ablation grid — idempotent runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Keep in sync with paper_assets (prefers MAGeomHerd/results/.../grid.csv).
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_3/T3_3_firing_time"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[T3.3] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[T3.3] starting firing-time ablation at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint3/T3_3_firing_time/run_T3_3.py" \
  --closed-run-dir "${REPO_ROOT}/MAGeomHerd/results/E1_v34c_cws_scale2" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[T3.3] complete at $(date -u +%FT%TZ)"
