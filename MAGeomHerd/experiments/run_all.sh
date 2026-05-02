#!/usr/bin/env bash
# Run all six Paper 1 D-experiments sequentially.
#
# Default: paper-grade (longer runs).
# Set QUICK=1 to use --quick mode for CI / smoke tests.
#
# Outputs land in archive/results/D_series_legacy/D{1..6}/ (legacy D-runners).
#
# This script intentionally has no parallelism — D5 alone uses 4 cores
# via numpy; running multiple experiments concurrently would over-
# subscribe a typical laptop. For an HPC cluster, replace each block
# with a job submission.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}"

QUICK_FLAG=""
if [[ "${QUICK:-0}" == "1" ]]; then
  QUICK_FLAG="--quick"
fi

run_d() {
  local script="$1"
  local label
  label="$(basename "${script}" .py)"
  echo
  echo "─── ${label} ──────────────────────────────────────────────"
  date
  python "${script}" ${QUICK_FLAG}
}

run_d archive/experiments_legacy/D1_calibration.py
run_d archive/experiments_legacy/D2_curvature_regime.py
run_d archive/experiments_legacy/D3_veff_collapse.py
run_d archive/experiments_legacy/D4_bridge.py
run_d archive/experiments_legacy/D5_tausign_ews.py
run_d archive/experiments_legacy/D6_vicsek.py

echo
echo "─── ALL DONE ─────────────────────────────────────────────────"
ls -la archive/results/D_series_legacy/
