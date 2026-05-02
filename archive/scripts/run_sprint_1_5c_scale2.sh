#!/usr/bin/env bash
# run_sprint_1_5c_scale2.sh — second scale-up. n_seeds 40→80, kappa_bar k_sigma unchanged.
# Goal: clear n_paired >= 20 on the kappa_bar vs srinivasan2026 headline pair.
# Expected wall-clock: ~25 min on M-series, $0.
#
# Wired to this repo: parallel_seed_runner + archive/diagnostics/triage_existing.py + analyze_v34.py
# Paper-stable alias: MAGeomHerd/results/E1_paper_headline → E1_v34c_cws_scale2;
# Run from repo root: `bash archive/scripts/run_sprint_1_5c_scale2.sh`

set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

CONFIG="MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml"
RESULTS_DIR="MAGeomHerd/results/E1_v34c_cws_scale2"
ART="${REPO}/MAGeomHerd/results/sprint_1_5"
mkdir -p "${ART}/logs" "${ART}/decisions"
LOG="${ART}/logs/e1_v34c_cws_scale2.log"
TRIAGE_LOG="${ART}/logs/triage_v34c.log"
DECISION_JSON="${ART}/decisions/decision_v34c_cws.json"
TRIAGE_JSON="${ART}/decisions/triage_summary_v34c.json"
CSV="$RESULTS_DIR/per_trajectory.csv"

[ -f "$CONFIG" ] || { echo "[ERR] config not found at $CONFIG"; exit 1; }

echo "==========================================================="
echo "P2  CWS scale-up #2 (400 trajectories, 8 workers, \$0)"
echo "    config: $CONFIG"
echo "    expected wall-clock: ~25 min on M-series"
echo "==========================================================="
python3 -m MAGeomHerd.parallel_seed_runner \
    --config "$CONFIG" \
    --substrates cws \
    --workers 8 \
    2>&1 | tee "$LOG"

echo
echo "==========================================================="
echo "P3  Triage v34c results"
echo "==========================================================="
[ -f "$CSV" ] || { echo "[ERR] missing $CSV"; exit 2; }
python3 "$REPO/archive/diagnostics/triage_existing.py" "$CSV" --json-out "$TRIAGE_JSON" | tee "$TRIAGE_LOG"

echo
echo "==========================================================="
echo "P5  G1 decision on CWS (v34c)"
echo "==========================================================="
python3 "$REPO/archive/diagnostics/analyze_v34.py" "$CSV" --bootstrap 5000 --gate 5 --tee "$DECISION_JSON"

echo
echo "════════════════════════════════════════════════════════════"
echo "WHAT TO LOOK FOR IN $DECISION_JSON"
echo
echo "  Headline pair: kappa_bar − srinivasan2026"
echo "    PASS  : n_paired >= 20, median Δ >= 5, CI excludes 0"
echo "    WEAK  : n_paired >= 20, median Δ >= 5, CI crosses 0   (MasterPlan §4 row 2)"
echo "    FAIL  : n_paired still < 20  →  TPR(kappa_bar) is the bottleneck, not seed count;"
echo "            re-examine kappa_bar formulation rather than scaling further."
echo
echo "  Expected n_paired at TPR(kappa_bar)=0.125, TPR(srinivasan)=0.81:"
echo "    240 super × 0.125 × 0.81 ≈ 24 paired   (gate cleared with margin)"
echo
echo "  Secondary checks:"
echo "    kappa_bar FPR : should hold ~0.30-0.40   (was 0.34 at v34b)"
echo "    kappa_bar TPR : should hold ~0.10-0.15   (was 0.125 at v34b)"
echo "    if either drifts >50% from v34b values  → seed-pool variance, not a config issue"
echo "════════════════════════════════════════════════════════════"
