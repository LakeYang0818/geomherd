#!/usr/bin/env bash
# run_sprint_1_5b_scale.sh — scale-up re-run with v34b config.
# Skips P0 (already triaged v33b) and P1 (already inspected kappa_bar trace).
# Runs only: P2 (calibration sprint at 40 seeds), P3 (triage), P5 (G1-style summary).
#
# Wired to this repo: parallel_seed_runner + triage_existing.py + analyze_v34.py
# (Downloads bundle referenced MAGeomHerd.scripts.* which are not present here.)

set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

CONFIG="$REPO/archive/configs/E1_headtohead_v34b_cws_scale.yaml"
RESULTS_DIR="$REPO/archive/results/E1_v34b_cws_scale"
mkdir -p "${REPO}/archive/logs" "${REPO}/archive/decisions"
LOG="${REPO}/archive/logs/e1_v34b_cws_scale.log"
TRIAGE_LOG="${REPO}/archive/logs/triage_v34b.log"
DECISION_JSON="${REPO}/archive/decisions/decision_v34b_cws.json"
TRIAGE_JSON="${REPO}/archive/decisions/triage_summary_v34b.json"
CSV="$RESULTS_DIR/per_trajectory.csv"

[ -f "$CONFIG" ] || { echo "[ERR] config not found at $CONFIG"; exit 1; }

echo "==========================================================="
echo "P2  CWS scale-up run (200 trajectories, 8 workers, \$0)"
echo "    config: $CONFIG"
echo "    expected wall-clock: ~12-15 min on M-series"
echo "==========================================================="
python3 -m MAGeomHerd.parallel_seed_runner \
    --config "$CONFIG" \
    --substrates cws \
    --workers 8 \
    2>&1 | tee "$LOG"

echo
echo "==========================================================="
echo "P3  Triage v34b results"
echo "==========================================================="
[ -f "$CSV" ] || { echo "[ERR] missing $CSV"; exit 2; }
python3 "$REPO/archive/diagnostics/triage_existing.py" "$CSV" --json-out "$TRIAGE_JSON" | tee "$TRIAGE_LOG"

echo
echo "==========================================================="
echo "P5  G1 decision on CWS (v34b)"
echo "==========================================================="
python3 "$REPO/archive/diagnostics/analyze_v34.py" "$CSV" --bootstrap 5000 --gate 5 --tee "$DECISION_JSON"

echo
echo "════════════════════════════════════════════════════════════"
echo "WHAT TO LOOK FOR IN $DECISION_JSON"
echo "  Headline pair: kappa_bar − srinivasan2026"
echo "    PASS  : n_paired >= 20, median Δ >= 5, CI excludes 0"
echo "    WEAK  : n_paired >= 20, median Δ >= 5, CI crosses 0   (MasterPlan §4 row 2: keep tone, weakened §4.1)"
echo "    FAIL  : n_paired < 20  OR median Δ < 5                (MasterPlan §4 row 3: switch to Framing 2')"
echo
echo "  Secondary check — kappa_bar FPR on subcritical:"
echo "    target after k_sigma=2.0: 0.20-0.40  (was 0.70 at k_sigma=1.5)"
echo "    if still > 0.50 → FPR didn't tighten enough; bump to k_sigma=2.5 and re-run"
echo "    if 0 across the board → over-tightened; revert k_sigma to 1.7"
echo "════════════════════════════════════════════════════════════"
