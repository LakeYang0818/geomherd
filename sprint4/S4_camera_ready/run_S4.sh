#!/usr/bin/env bash
# Sprint 4 S4 — camera-ready audit. Idempotent. Always re-runs (audit only).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK_DIR="${REPO_ROOT}/MAGeomHerd/results/sprint_4/S4_camera_ready"

mkdir -p "${TASK_DIR}"
echo "[S4] starting camera-ready audit at $(date -u +%FT%TZ)"
python "${REPO_ROOT}/sprint4/S4_camera_ready/run_S4.py" \
  --repo-root "${REPO_ROOT}" \
  --out-dir "${TASK_DIR}" \
  2>&1 | tee "${TASK_DIR}/run.log"
echo "[S4] complete at $(date -u +%FT%TZ)"
