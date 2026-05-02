#!/usr/bin/env bash
# Sprint 2 Priority D — 13F real-data retrospective
# Produces the `app:realdata` qualitative panel.
# Per masterplan §24, NO main-text claim derives from this.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRIORITY_DIR="sprint2/04_realdata"
INGEST_DIR="MAGeomHerd/data/realdata/13f"
GRAPH_DIR="MAGeomHerd/data/realdata/fund_graph"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_realdata"
LOG_DIR="$OUT_DIR/logs"

mkdir -p "$INGEST_DIR" "$GRAPH_DIR" "$OUT_DIR" "$LOG_DIR"

OFFLINE_FLAG=""
if [ "${SPRINT2_OFFLINE:-0}" = "1" ]; then
    OFFLINE_FLAG="--offline"
    echo "[2d] OFFLINE mode — using cache only"
fi

echo "================================================================"
echo "  Sprint 2 Priority D — 13F real-data retrospective"
echo "  Ingest dir : $INGEST_DIR"
echo "  Graph dir  : $GRAPH_DIR"
echo "  Output     : $OUT_DIR"
echo "================================================================"

# ---- Step 1: Ingest 13F filings ---------------------------------------
echo "[2d] Step 1: 13F ingest..."
python -m sprint2.04_realdata.sec_13f_ingest \
    --out-dir "$INGEST_DIR" \
    $OFFLINE_FLAG \
    2>&1 | tee "$LOG_DIR/ingest.log"

# ---- Step 2: Build fund agent graph + κ̄_OR trajectory ----------------
echo "[2d] Step 2: fund agent graph + κ̄_OR..."
python -m sprint2.04_realdata.fund_graph \
    --in-dir "$INGEST_DIR" \
    --out-dir "$GRAPH_DIR" \
    2>&1 | tee "$LOG_DIR/fund_graph.log"

# ---- Step 3: G1 retrospective -----------------------------------------
echo "[2d] Step 3: G1 retrospective panel..."
python -m sprint2.04_realdata.G1_realdata_retrospective \
    --history "$GRAPH_DIR/kappa_bar_history.json" \
    --out-dir "$OUT_DIR" \
    2>&1 | tee "$LOG_DIR/retrospective.log"

# ---- Step 4: Surface summary ------------------------------------------
ln -sf "$OUT_DIR/retrospective.json" "$OUT_DIR/summary.json" 2>/dev/null || \
    cp "$OUT_DIR/retrospective.json" "$OUT_DIR/summary.json"

echo "================================================================"
echo "  Sprint 2 Priority D complete."
echo "  Retrospective panel : $OUT_DIR/retrospective.png"
echo "  Summary             : $OUT_DIR/summary.json"
echo "  NOTE: qualitative panel only — no main-text claim."
echo "================================================================"
