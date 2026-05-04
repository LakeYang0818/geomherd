#!/usr/bin/env bash
# run_e1_v34d_headline.sh — full E1 v34d headline sweep on EC2 (many cores).
#
# Invoked from cloud/ec2/run_sprints.sh when RUN_E1_V34D_ONLY=1, or manually:
#   cd /home/ec2-user/geomherd && source .venv/bin/activate && bash cloud/ec2/run_e1_v34d_headline.sh
#
# Env (optional):
#   E1_CONFIG                       YAML path (default: v34d binary headline)
#   E1_PARALLEL_WORKERS             int — passed as --workers (omit = YAML auto ≈ ncpu−4)
#   E1_BUILD_PUBLICATION_TABLES     1 (default) or 0 — run build_v34d_publication_tables.py after E1
#
# Wall-clock (rough): ~3–5 h on ~60 workers with LP curvature per job on a 64 vCPU box.

set -euxo pipefail

REPO_DIR="${REPO_DIR:-/home/ec2-user/geomherd}"
cd "$REPO_DIR"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CFG="${E1_CONFIG:-MAGeomHerd/configs/E1_headtohead_v34d_cws_binary.yaml}"
export E1_CFG_PATH="$CFG"
OUT_DIR="$(python3 -c 'import os,yaml;print(yaml.safe_load(open(os.environ["E1_CFG_PATH"]))["output_dir"])')"

WORKER_ARGS=()
if [[ -n "${E1_PARALLEL_WORKERS:-}" ]]; then
  WORKER_ARGS+=(--workers "${E1_PARALLEL_WORKERS}")
fi

echo "[e1_v34d] config=${CFG}"
echo "[e1_v34d] output_dir=${OUT_DIR}"
echo "[e1_v34d] workers=${E1_PARALLEL_WORKERS:-yaml_auto}"

python -m MAGeomHerd.parallel_seed_runner \
  --config "${CFG}" \
  "${WORKER_ARGS[@]}"

if [[ "${E1_BUILD_PUBLICATION_TABLES:-1}" == "1" ]]; then
  echo "[e1_v34d] building paper/auto from ${OUT_DIR}"
  python scripts/build_v34d_publication_tables.py \
    --v34d-dir "${OUT_DIR}" \
    --out-dir paper/auto/
fi

echo "[e1_v34d] done"
