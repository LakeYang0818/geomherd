#!/bin/bash
# AUTOGEN by scripts/run_n_scaling.py emit-runner — N-scaling sweep wrapper.
# Run from the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."

# Amazon Linux 2023 EC2 often has only `python3`, not `python`.
PYTHON="${PYTHON:-python3}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR=MAGeomHerd/results/_n_scaling_logs_${TS}
mkdir -p "$LOG_DIR"

echo "[N=66] starting..."
"$PYTHON" -m MAGeomHerd.parallel_seed_runner --config MAGeomHerd/configs/E2_n_scaling_N66.yaml 2>&1 | tee "$LOG_DIR/N66.log"
echo "[N=66] done"

echo "[N=200] starting..."
"$PYTHON" -m MAGeomHerd.parallel_seed_runner --config MAGeomHerd/configs/E2_n_scaling_N200.yaml 2>&1 | tee "$LOG_DIR/N200.log"
echo "[N=200] done"

echo "[N=500] starting..."
"$PYTHON" -m MAGeomHerd.parallel_seed_runner --config MAGeomHerd/configs/E2_n_scaling_N500.yaml 2>&1 | tee "$LOG_DIR/N500.log"
echo "[N=500] done"

echo "all N done; aggregating..."
"$PYTHON" scripts/run_n_scaling.py aggregate --N-values 66 200 500 --kappa 1.8
