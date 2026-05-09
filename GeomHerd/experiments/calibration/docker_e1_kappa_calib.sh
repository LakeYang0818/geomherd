#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS="${E1_CALIB_SEEDS:-5}"

docker run --rm \
  -e "E1_CALIB_SEEDS=${SEEDS}" \
  -v "${ROOT}:/work" \
  -w /work \
  python:3.12-bookworm \
  bash -lc '
    set -euo pipefail
    pip install --no-cache-dir -q "numpy>=1.24" "scipy>=1.10" "pyyaml>=6" "networkx>=3" "POT>=0.9"
    export PYTHON=python
    bash GeomHerd/experiments/calibration/e1_kappa_calib_sweep.sh
  '
