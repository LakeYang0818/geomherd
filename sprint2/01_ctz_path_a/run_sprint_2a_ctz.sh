#!/usr/bin/env bash
# Sprint 2 Priority A — CTZ Path A continuous-spin edges
# Closes the §4.1 ≥2-ABMs commitment by re-running E1 on CTZ with the
# Path A multi-asset cosine kernel.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRIORITY_DIR="sprint2/01_ctz_path_a"
CONFIG="$PRIORITY_DIR/E1_headtohead_v35_ctz_path_a.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_ctz_path_a"
SANITY_DIR="$OUT_DIR/sanity"
LOG_DIR="$OUT_DIR/logs"

mkdir -p "$OUT_DIR" "$LOG_DIR" "$SANITY_DIR"

echo "================================================================"
echo "  Sprint 2 Priority A — CTZ Path A"
echo "  Repo root : $REPO_ROOT"
echo "  Config    : $CONFIG"
echo "  Output    : $OUT_DIR"
echo "================================================================"

# ---- Step 1 : Path A sanity diagnostic ---------------------------------
echo "[2a] Step 1: single-trajectory sanity check..."
python -m sprint2.01_ctz_path_a.sanity_ctz_path_a \
    --sweep 2.0 --seed 7 \
    --out-dir "$SANITY_DIR" \
    2>&1 | tee "$LOG_DIR/sanity.log"

SANITY_VERDICT=$(python -c "
import json
data = json.load(open('$SANITY_DIR/sanity.json'))
print(data['gate']['verdict'])
")
echo "[2a] Sanity verdict: $SANITY_VERDICT"

if [ "$SANITY_VERDICT" != "PASS" ]; then
    echo "[2a] WARNING: sanity check did not PASS. Aborting full E1 run."
    echo "[2a] Investigate $SANITY_DIR/sanity.json"
    exit 2
fi

# ---- Step 2 : full E1 on CTZ Path A ------------------------------------
echo "[2a] Step 2: full E1 run (80 seeds × 5 sweep)..."
python -m sprint2.01_ctz_path_a.E1_path_a_runner \
    --config "$CONFIG" \
    --substrate ctz \
    2>&1 | tee "$LOG_DIR/e1_v35_ctz_path_a.log"

# ---- Step 3 : surface verdict ------------------------------------------
GATE_VERDICT=$(python -c "
import json
data = json.load(open('$OUT_DIR/summary.json'))
print(data['gate']['verdict'])
")

echo "================================================================"
echo "  Sprint 2 Priority A complete."
echo "  Sanity verdict      : $SANITY_VERDICT"
echo "  E1 gate verdict     : $GATE_VERDICT"
echo "  Per-trajectory rows : $OUT_DIR/per_trajectory.json"
echo "  Summary             : $OUT_DIR/summary.json"
echo "================================================================"
