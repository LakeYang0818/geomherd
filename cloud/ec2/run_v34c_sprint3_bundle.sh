#!/usr/bin/env bash
# run_v34c_sprint3_bundle.sh — EC2: materialize per-trajectory npz under E1_v34c_cws_scale2
# for REALIZED Sprint 3 (App F).  Run after the headline E1 aggregate exists
# (config_used.yaml + raw_results.json in the same directory).
#
# Env (optional):
#   REPO_DIR      — repo root (default: /home/ec2-user/geomherd if that path exists,
#                   else the repo containing this script — works on laptop + EC2)
#   E1_V34C_DIR   — default: MAGeomHerd/results/E1_v34c_cws_scale2
#   BUNDLE_WORKERS — default: auto (max(1, ncpu-4))
#   BUNDLE_SUPERCRITICAL_ONLY — default: 1  (≈ 3×80 jobs for stock v34c yaml)
#   BUNDLE_FORCE  — set to 1 to overwrite existing seed_*_kappa_* dirs
#
# BLAS: pin threads before Python (matches parallel_seed_runner practice).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_REPO_FROM_SCRIPT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -d /home/ec2-user/geomherd ]]; then
    REPO_DIR="/home/ec2-user/geomherd"
  else
    REPO_DIR="${_REPO_FROM_SCRIPT}"
  fi
fi
cd "$REPO_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

E1_V34C_DIR="${E1_V34C_DIR:-MAGeomHerd/results/E1_v34c_cws_scale2}"
WORKERS="${BUNDLE_WORKERS:-auto}"

# macOS /bin/bash 3.2 + `set -u`: expanding "${EMPTY_ARRAY[@]}" errors — build one non-empty argv list.
CMD=(
  python scripts/regenerate_v34c_cws_sprint3_bundle.py
  --e1-dir "${E1_V34C_DIR}"
  --workers "${WORKERS}"
)
if [[ "${BUNDLE_SUPERCRITICAL_ONLY:-1}" == "1" ]]; then
  CMD+=(--supercritical-only)
fi
if [[ "${BUNDLE_FORCE:-0}" == "1" ]]; then
  CMD+=(--force)
fi

echo "==> v34c Sprint 3 bundle: e1_dir=${E1_V34C_DIR} workers=${WORKERS} supercritical_only=${BUNDLE_SUPERCRITICAL_ONLY:-1}"
"${CMD[@]}" "$@"

echo "==> Done. Next (on box or laptop): FORCE=1 bash sprint3/run_sprint3_all.sh && rsync -a results/sprint_3/ MAGeomHerd/results/sprint_3/"
