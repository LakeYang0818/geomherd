#!/usr/bin/env bash
# =============================================================================
# run_v34_cws_calibrate.sh
# Sprint 1.5 calibration run. CWS substrate only. Free (no LLM cost).
# Expected wall time on M-series Mac with 8 workers: ~6–10 min for 50 jobs.
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

CFG="$REPO/archive/configs/E1_headtohead_v34_cws_calibrate.yaml"
mkdir -p "${REPO}/archive/logs" "${REPO}/archive/decisions"
LOG="${REPO}/archive/logs/e1_v34_cws_calibrate.log"
DECISION_JSON="${REPO}/archive/decisions/decision_v34_calibrate.json"
WORKERS="${WORKERS:-8}"

cat <<EOF
════════════════════════════════════════════════════════
E1 v3.4 — CWS-only calibration sprint
Config: $CFG
Workers: $WORKERS
LLM cost: \$0  (LLM-agent disabled until event-detection fixed)
Estimated time: 6–10 min on M-series, 50 trajectories
════════════════════════════════════════════════════════
EOF

# ---- 1. Pre-flight ---------------------------------------------------------
[[ -f "$CFG" ]] || { echo "ERROR: config not found: $CFG"; exit 1; }
echo "[1/5] ✓ Config found"

# ---- 2. Sanity-check: assert LLM disabled, thresholds patched -------------
python3 - <<PY
import yaml, sys
cfg = yaml.safe_load(open("$CFG"))
assert cfg["substrates"]["llm_agent"]["enabled"] is False, "LLM-agent must be disabled in calibrate run"
assert cfg["substrates"]["cws"]["enabled"] is True
assert cfg["diagnostics"]["geomherd_kappa_bar"]["k_sigma"] <= 2.0, "kappa_bar still too tight"
_sand = cfg["diagnostics"]["sandhu2016"]
_sk = float(_sand.get("k_sigma", _sand.get("corr_cfg", {}).get("k_sigma", 99)))
assert _sk <= 2.0, "sandhu2016 k_sigma still too tight"
assert cfg["diagnostics"]["csad_simple"]["k_sigma"] >= 3.5, "csad still too loose"
assert cfg["sweep"]["n_seeds_per_value"] >= 10, "need >=10 seeds per value"
n_super = sum(1 for v in cfg["sweep"]["values"] if v >= 1.0) * cfg["sweep"]["n_seeds_per_value"]
print(f"  n_supercritical_trajectories = {n_super}  (target >= 30)")
assert n_super >= 30, "fewer than 30 supercritical trajectories — bump n_seeds_per_value"
print("[OK] config sanity verified")
PY
echo "[2/5] ✓ Config sanity verified"

# ---- 3. Run with multiprocess seed pool -----------------------------------
echo "[3/5] ▶ Running E1 v34 (CWS only, $WORKERS workers)..."
echo "       Logging to $LOG"
echo "       Live progress: tail -f $LOG"

python3 -m MAGeomHerd.parallel_seed_runner \
    --config "$CFG" \
    --workers "$WORKERS" \
    --substrates cws \
    2>&1 | tee "$LOG"

echo "[3/5] ✓ Run complete"

# ---- 4. Triage the new per_trajectory.csv ---------------------------------
NEW_CSV="${REPO}/$(python3 -c "import yaml; print(yaml.safe_load(open(r'$CFG'))['output_dir'])")/per_trajectory.csv"
[[ -f "$NEW_CSV" ]] || { echo "ERROR: $NEW_CSV not produced"; exit 2; }
echo "[4/5] ▶ Triaging new results..."
python3 "$REPO/archive/diagnostics/triage_existing.py" "$NEW_CSV" --json-out "${REPO}/archive/decisions/triage_summary_v34_calibrate.json" \
    | tee "${REPO}/archive/logs/triage_v34.log"
echo "[4/5] ✓ Triage written to ${REPO}/archive/logs/triage_v34.log"

# ---- 5. Decision summary --------------------------------------------------
echo "[5/5] ▶ Decision summary..."
python3 "$REPO/archive/diagnostics/analyze_v34.py" "$NEW_CSV" --bootstrap 5000 --gate 5 --tee "$DECISION_JSON"
echo "[5/5] ✓ Decision summary written to $DECISION_JSON"

cat <<EOF

════════════════════════════════════════════════════════
WHAT TO LOOK FOR
  1. geomherd_kappa_bar fire-rate on supercritical CWS:
        target >= 0.7  (was 0.0 in v33b)
        if still 0   → kappa_bar implementation bug, run archive/diagnostics/diagnose_kappa_bar.py
  2. csad_simple FPR on subcritical CWS:
        target <= 0.1  (was 1.0 in v33b)
        if still > 0.5 → adaptive baseline window broken
  3. Δ = lead(kappa_bar) − lead(srinivasan2026) on supercritical CWS:
        gate: median >= 5 AND CI excludes 0 on n_paired >= 20
        ${DECISION_JSON##*/} reports gate_pass / gate_fail directly
════════════════════════════════════════════════════════
EOF
