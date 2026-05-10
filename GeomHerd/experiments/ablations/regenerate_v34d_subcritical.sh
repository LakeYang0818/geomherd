#!/usr/bin/env bash
# regenerate_v34d_subcritical.sh
# -----------------------------------------------------------------------------
# Extends the v34d trace cache to subcritical sweep values so β_- (and any

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

V34D_DIR="GeomHerd/results/E1_v34d_cws_binary"
CACHE_ROOT="GeomHerd/results/v34d_traces_cache"

if [[ ! -f "$V34D_DIR/config_used.yaml" ]]; then
    echo "ERROR: $V34D_DIR/config_used.yaml not found." >&2
    exit 1
fi

N_SUPER_CACHED=$(ls "$CACHE_ROOT"/seed_*_sweep_*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "Pre-extension cache size: $N_SUPER_CACHED files"

WORKERS="${V34D_REGEN_WORKERS:-4}"
python GeomHerd/experiments/sprint3/regenerate_v34d_traces.py \
    --v34d-dir "$V34D_DIR" \
    --cache-root "$CACHE_ROOT" \
    --workers "$WORKERS"

N_TOTAL=$(ls "$CACHE_ROOT"/seed_*_sweep_*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "Post-extension cache size: $N_TOTAL files"
echo "Δ added: $((N_TOTAL - N_SUPER_CACHED))"

echo ""
echo "Per-sweep counts:"
ls "$CACHE_ROOT"/seed_*_sweep_*.npz \
    | awk -F'sweep_' '{print $2}' \
    | awk -F'.npz' '{print $1}' \
    | sort | uniq -c
