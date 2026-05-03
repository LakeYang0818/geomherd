#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
CFG="${E1_CONFIG:-MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml}"
SEEDS="${E1_CALIB_SEEDS:-5}"

command -v "${PY}" >/dev/null 2>&1 || { echo "not found: ${PY}" >&2; exit 1; }

for k in 1.0 1.5 2.0 2.5 3.0; do
  for dir in up down abs; do
    "${PY}" -m MAGeomHerd.experiments.E1_lead_time_headtohead \
      --config "${CFG}" \
      --quick --n-seeds-per-value "${SEEDS}" \
      --kappa-bar-k-sigma "${k}" --kappa-bar-direction "${dir}" \
      --output-suffix "_calib_k${k}_${dir}"
  done
done
