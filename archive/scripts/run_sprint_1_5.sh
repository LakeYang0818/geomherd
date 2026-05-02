#!/usr/bin/env bash
# =============================================================================
# run_sprint_1_5.sh
# Single command to execute Sprint 1.5 in order. Stops at first checkpoint
# failure with a clear next-step.
#
# Phases:
#   P0   triage existing v33b CSV                         (~5s, $0)
#   P1   diagnose kappa_bar on one supercritical traj    (~30s, $0)
#   P2   recalibrate CWS thresholds + run CWS-only        (~10min, $0)
#   P3   evaluate G1 on CWS  → DECISION POINT
#   P4   fix LLM-agent event detection (mock first)       (~2min, $0)
#   P5   full run with calibrated LLM-agent              (~30–60min, ~$30–60)
#   P6   evaluate G1 across both substrates  → FINAL DECISION
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

SPRINT="${REPO}/MAGeomHerd/results/sprint_1_5"
mkdir -p "${SPRINT}/logs" "${SPRINT}/decisions" "${SPRINT}/plots"

CFG_CALIBRATE="$REPO/archive/configs/E1_headtohead_v34_cws_calibrate.yaml"
CFG_FULL="$REPO/archive/configs/E1_headtohead_v34_full.yaml"
WORKERS="${WORKERS:-8}"

div() { printf '\n%s\n%s\n%s\n\n' \
              "===========================================================" \
              "$1" \
              "==========================================================="; }

# ---------------------------------------------------------------------------
# P0 — triage the v33b CSV (no compute)
# ---------------------------------------------------------------------------
div "P0  Triage existing v33b results"
LATEST_V33B_CSV="MAGeomHerd/results/E1_quick_fix_v33b/per_trajectory.csv"
if [[ -f "$LATEST_V33B_CSV" ]]; then
    python3 "$REPO/archive/diagnostics/triage_existing.py" "$LATEST_V33B_CSV" --json-out "${SPRINT}/decisions/triage_summary_v33b.json"
else
    FALLBACK_CSV="$REPO/archive/results/E1_v34b_cws_scale/per_trajectory.csv"
    [[ -f "$FALLBACK_CSV" ]] || { echo "[ERR] No triage CSV (expected $LATEST_V33B_CSV or $FALLBACK_CSV)"; exit 1; }
    python3 "$REPO/archive/diagnostics/triage_existing.py" "$FALLBACK_CSV" \
        --json-out "${SPRINT}/decisions/triage_summary_v33b.json"
fi

# ---------------------------------------------------------------------------
# P1 — diagnose kappa_bar on one trajectory (CWS, supercritical, free)
# ---------------------------------------------------------------------------
div "P1  Single-trajectory κ̄_OR raw-trace check"
python3 "$REPO/archive/diagnostics/diagnose_kappa_bar.py" \
    --config "$CFG_CALIBRATE" \
    --sweep 1.8 --seed 0 \
    --out "${SPRINT}/plots/kappa_bar_trace.png" --json "${SPRINT}/plots/kappa_bar_trace.json"
echo "(inspect ${SPRINT}/plots/kappa_bar_trace.png — abort here if pathology a/b/c reported)"

# ---------------------------------------------------------------------------
# P2 — CWS-only run with calibrated thresholds, parallel seeds
# ---------------------------------------------------------------------------
div "P2  CWS calibrate run (50 trajectories, $WORKERS workers, \$0)"
WORKERS="$WORKERS" bash "$REPO/archive/scripts/run_v34_cws_calibrate.sh"

# ---------------------------------------------------------------------------
# P3 — G1 decision on CWS
# ---------------------------------------------------------------------------
div "P3  G1 decision on CWS"
NEW_CSV="${REPO}/$(python3 -c "import yaml; print(yaml.safe_load(open(r'$CFG_CALIBRATE'))['output_dir'])")/per_trajectory.csv"
python3 "$REPO/archive/diagnostics/analyze_v34.py" "$NEW_CSV" --bootstrap 5000 --gate 5 --tee "${SPRINT}/decisions/decision_v34_cws.json"

GATE_PASS_CWS="$(python3 -c "
import json
d = json.load(open('${SPRINT}/decisions/decision_v34_cws.json'))
hl = d['decision'].get('cws')
print('1' if hl and hl.get('gate_pass') else '0')
")"
if [[ "$GATE_PASS_CWS" != "1" ]]; then
    cat <<EOF
────────────────────────────────────────────────────────────
  G1 did NOT pass on CWS. Inspect ${SPRINT}/decisions/decision_v34_cws.json.
  Per Decision Rule (MasterPlan §4):
    row 2 (median Δ ≥ 5 but CI crosses 0)  → keep Ricci tone, weakened §4.1
    row 3 (median Δ < 5 OR cannot compute) → switch to Framing 2'
  Re-running LLM-agent at this stage adds nothing.
────────────────────────────────────────────────────────────
EOF
    exit 0
fi
echo "✓ G1 PASS on CWS — proceeding to LLM-agent fix"

# ---------------------------------------------------------------------------
# P4 — LLM event-detection fix (mock first, free)
# ---------------------------------------------------------------------------
div "P4  LLM-agent event-detection fix (mock LLM, \$0)"
python3 "$REPO/sprint2/fix_llm_event_detection.py" \
    --config "$CFG_FULL" \
    --sweep 0.9 --seed 0 --use-mock \
    --out-png "${SPRINT}/plots/llm_event_diagnosis_mock.png" \
    --out-json "${SPRINT}/plots/llm_event_diagnosis_mock.json"

EVENT_OK_MOCK="$(python3 -c "
import json
d = json.load(open('${SPRINT}/plots/llm_event_diagnosis_mock.json'))
e2 = d['event_t_definition_2_order_param']
print('1' if e2 > d['skip_initial'] else '0')
")"
if [[ "$EVENT_OK_MOCK" != "1" ]]; then
    cat <<EOF
────────────────────────────────────────────────────────────
  Order-parameter event detector did NOT find an event on
  the mock LLM run. The fix is more involved than a detector
  swap — inspect llm_action_stream.csv and the mock action
  generator. Stopping before spending Bedrock \$\$.
────────────────────────────────────────────────────────────
EOF
    exit 0
fi
echo "✓ Event detector OK on mock LLM"

# ---------------------------------------------------------------------------
# P5 — full run (CWS + LLM-agent), real Bedrock, multithreaded
# ---------------------------------------------------------------------------
div "P5  Full run with both substrates (~\$30–60, ~30–60 min)"
read -p "Proceed to full run with real Bedrock? [y/N] " -n 1 -r
echo
[[ "$REPLY" =~ ^[Yy]$ ]] || { echo "Skipping P5/P6 — re-run when ready."; exit 0; }

python3 -m MAGeomHerd.parallel_seed_runner \
    --config "$CFG_FULL" \
    --workers "$WORKERS" \
    2>&1 | tee "${SPRINT}/logs/e1_v34_full.log"

# ---------------------------------------------------------------------------
# P6 — final G1 decision across both substrates
# ---------------------------------------------------------------------------
div "P6  Final G1 decision (CWS + LLM-agent)"
FULL_CSV="${REPO}/$(python3 -c "import yaml; print(yaml.safe_load(open(r'$CFG_FULL'))['output_dir'])")/per_trajectory.csv"
python3 "$REPO/archive/diagnostics/analyze_v34.py" "$FULL_CSV" --bootstrap 5000 --gate 5 --tee "${SPRINT}/decisions/decision_v34_full.json"
echo
echo "════════════════════════════════════════════════════════"
echo "Sprint 1.5 complete. Inspect ${SPRINT}/decisions/decision_v34_full.json."
echo "════════════════════════════════════════════════════════"
