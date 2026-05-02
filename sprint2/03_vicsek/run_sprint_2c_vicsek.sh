#!/usr/bin/env bash
# Sprint 2 Priority C — Vicsek out-of-domain lead-time
# Probes whether the agent-graph Ricci framework generalizes beyond
# financial herding. Decision target: AUROC excludes random (CI > 0.5)
# and degradation < 50% relative to ABM headline 0.91.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRIORITY_DIR="sprint2/03_vicsek"
CONFIG="$PRIORITY_DIR/vicsek_lead_time.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_vicsek"
LOG_DIR="$OUT_DIR/logs"

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "================================================================"
echo "  Sprint 2 Priority C — Vicsek lead-time"
echo "  Repo root : $REPO_ROOT"
echo "  Config    : $CONFIG"
echo "  Output    : $OUT_DIR"
echo "================================================================"

python -m sprint2.03_vicsek.D6_vicsek_lead_time \
    --config "$CONFIG" \
    2>&1 | tee "$LOG_DIR/vicsek_lead_time.log"

GATE_VERDICT=$(python -c "
import json
data = json.load(open('$OUT_DIR/summary.json'))
print(data['gate']['verdict'])
")

AUROC_VICSEK=$(python -c "
import json
data = json.load(open('$OUT_DIR/auroc_vs_abm.json'))
print(f\"{data['auroc_vicsek']:.3f}\")
")

echo "================================================================"
echo "  Sprint 2 Priority C complete."
echo "  Verdict             : $GATE_VERDICT"
echo "  Vicsek AUROC        : $AUROC_VICSEK"
echo "  ABM headline AUROC  : 0.91"
echo "  Summary             : $OUT_DIR/summary.json"
echo "================================================================"
