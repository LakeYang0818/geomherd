#!/usr/bin/env bash
# regenerate_v34d_subcritical.sh
# -----------------------------------------------------------------------------
# Extends the v34d trace cache to subcritical sweep values so β_- (and any
# follow-on detector) can be evaluated with non-zero subcritical denominator.
#
# Why: the current cache at MAGeomHerd/results/v34d_traces_cache/ was generated
# with --supercritical-only, so it contains 80 seeds × {1.20, 1.80, 2.50} = 240
# traces. To compute honest FAR_sub for β_- we need 80 seeds × {0.50, 0.80} =
# 160 additional subcritical traces. The regenerator skips already-cached files,
# so this command incrementally extends the cache.
#
# Wall-clock estimate: subcritical rollouts have no cascade and run faster than
# supercritical ones, so on a 4-worker laptop expect ~30-50% of the original
# super-cache time, ≈ 30-50 minutes total.
#
# Usage:
#   bash scripts/regenerate_v34d_subcritical.sh
# -----------------------------------------------------------------------------

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

V34D_DIR="MAGeomHerd/results/E1_v34d_cws_binary"
CACHE_ROOT="MAGeomHerd/results/v34d_traces_cache"

if [[ ! -f "$V34D_DIR/config_used.yaml" ]]; then
    echo "ERROR: $V34D_DIR/config_used.yaml not found." >&2
    exit 1
fi

# Sanity-check that the headline cache is already in place.
N_SUPER_CACHED=$(ls "$CACHE_ROOT"/seed_*_sweep_*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "Pre-extension cache size: $N_SUPER_CACHED files"

# Run the regenerator WITHOUT --supercritical-only so it fills in the missing
# subcritical sweep values. Cached files are skipped automatically.
WORKERS="${V34D_REGEN_WORKERS:-4}"
python scripts/regenerate_v34d_traces.py \
    --v34d-dir "$V34D_DIR" \
    --cache-root "$CACHE_ROOT" \
    --workers "$WORKERS"

N_TOTAL=$(ls "$CACHE_ROOT"/seed_*_sweep_*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "Post-extension cache size: $N_TOTAL files"
echo "Δ added: $((N_TOTAL - N_SUPER_CACHED))"

# Per-sweep counts so we can verify the cache is now balanced.
echo ""
echo "Per-sweep counts:"
ls "$CACHE_ROOT"/seed_*_sweep_*.npz \
    | awk -F'sweep_' '{print $2}' \
    | awk -F'.npz' '{print $1}' \
    | sort | uniq -c
