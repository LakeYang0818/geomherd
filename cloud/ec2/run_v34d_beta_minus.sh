#!/usr/bin/env bash
# run_v34d_beta_minus.sh — EC2-oriented β⁻ subcritical extension + honest detector v2.
#
# Prerequisites (must be present on the instance — ship via `2_sync_to_cloud.sh`
# from a laptop tree that already has E1 headline + supercritical trace cache):
#   MAGeomHerd/results/E1_v34d_cws_binary/config_used.yaml
#   MAGeomHerd/results/v34d_traces_cache/seed_*_sweep_*.npz
#
# Env:
#   REPO_DIR           — repo root (default: parent of cloud/, inferred from this script)
#   V34D_REGEN_WORKERS — passed to regenerate_v34d_traces.py --workers
#       Default on laptop: 4 (via scripts/regenerate_v34d_subcritical.sh).
#       On large EC2: set explicitly, e.g. for ~64 vCPU LP-heavy host:
#           export V34D_REGEN_WORKERS=48
#       If unset and the machine reports ≥32 CPUs, this script auto-sets
#       min(n-8, 56) (e.g. 64 vCPU → 56 workers) to limit LP RAM pressure.
#
# Usage (inside activated venv at repo root):
#   bash cloud/ec2/run_v34d_beta_minus.sh
#   V34D_REGEN_WORKERS=48 bash cloud/ec2/run_v34d_beta_minus.sh
#
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_REPO_ROOT="$(cd "$_SCRIPT_DIR/../.." && pwd)"
REPO_DIR="${REPO_DIR:-$_REPO_ROOT}"
cd "$REPO_DIR"

echo "[v34d_beta_minus] REPO_DIR=$REPO_DIR"

# Auto worker count on fat instances (LP rollouts are RAM-heavy — cap at 56).
if [[ -z "${V34D_REGEN_WORKERS:-}" ]]; then
  _n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 4)
  if ((_n >= 32)); then
    _w=$((_n - 8))
    ((_w > 56)) && _w=56
    export V34D_REGEN_WORKERS=$_w
    echo "[v34d_beta_minus] auto V34D_REGEN_WORKERS=$V34D_REGEN_WORKERS (host CPUs≈$_n)"
  fi
fi

CFG="$REPO_DIR/MAGeomHerd/results/E1_v34d_cws_binary/config_used.yaml"
CACHE="$REPO_DIR/MAGeomHerd/results/v34d_traces_cache"
if [[ ! -f "$CFG" ]]; then
  echo "[v34d_beta_minus] ERROR: missing $CFG" >&2
  echo "  Sync from laptop after headline E1 exists, or reduce tarball excludes so E1_v34d ships." >&2
  exit 2
fi
if ! compgen -G "$CACHE/seed_*_sweep_*.npz" >/dev/null; then
  echo "[v34d_beta_minus] ERROR: no seed_*_sweep_*.npz under $CACHE" >&2
  echo "  Laptop: ensure MAGeomHerd/results/v34d_traces_cache is populated, then re-run 2_sync." >&2
  exit 2
fi

# Repo tarball excludes paper/; macros path still lives under paper/auto for pull parity.
mkdir -p "$REPO_DIR/paper/auto"

echo "[v34d_beta_minus] Step 1: regenerate_v34d_subcritical.sh (V34D_REGEN_WORKERS=${V34D_REGEN_WORKERS:-4})"
bash scripts/regenerate_v34d_subcritical.sh

echo "[v34d_beta_minus] Step 2: beta_minus_detector_v2.py"
python3 scripts/beta_minus_detector_v2.py \
  --cache-root MAGeomHerd/results/v34d_traces_cache \
  --out-dir MAGeomHerd/results/v34d_beta_minus \
  --tex-out paper/auto/beta_minus_macros.tex \
  --v34d-dir MAGeomHerd/results/E1_v34d_cws_binary

echo "[v34d_beta_minus] OK — summary: MAGeomHerd/results/v34d_beta_minus/beta_minus_summary.json"
