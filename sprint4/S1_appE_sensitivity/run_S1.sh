#!/usr/bin/env bash
# Sprint 4 S1 — App E sensitivity sweeps.
# Long-pole task (~3h with full grid). Honors S1_QUICK=1 and S1_ALLOW_PSEUDO=1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_4/S1_appE_sensitivity"
SUMMARY="${TASK_DIR}/summary.json"

if [[ -f "${SUMMARY}" && "${FORCE:-0}" != "1" ]]; then
  echo "[S1] summary.json present, skipping (set FORCE=1 to re-run)"
  exit 0
fi

mkdir -p "${TASK_DIR}"
echo "[S1] starting App E sensitivity sweeps at $(date -u +%FT%TZ)"

ARGS=(
  --out-dir "${TASK_DIR}"
  --e1-driver "${REPO_ROOT}/MAGeomHerd/driver.py"
  --n-seeds 20
)
if [[ "${S1_QUICK:-0}" == "1" ]];        then ARGS+=(--quick); fi
if [[ "${S1_ALLOW_PSEUDO:-0}" == "1" ]]; then ARGS+=(--allow-pseudo); fi
if [[ "${S1_PSEUDO_SWEEP:-0}" == "1" ]]; then ARGS+=(--pseudo-sweep); fi

python "${REPO_ROOT}/sprint4/S1_appE_sensitivity/run_S1.py" "${ARGS[@]}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[S1] complete at $(date -u +%FT%TZ)"
