#!/usr/bin/env bash
# Pull E2 N-scaling results from S3 (EC2 source of truth), then aggregate into
# paper_assets JSON + paper/auto macros. Order is guaranteed in this script.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$ROOT/cloud/laptop/sync_e2_n_scaling_results.sh"

cd "$ROOT"
python GeomHerd/experiments/scaling/run_n_scaling.py aggregate --N-values 66 200 500 --kappa 1.8
python GeomHerd/experiments/scaling/run_n_scaling.py aggregate --variant knn --N-values 66 200 500 --kappa 1.8

echo "[sync_then_aggregate_n_scaling] ✅ Done. Optional: python GeomHerd/paper_assets/generate_all_assets.py"
