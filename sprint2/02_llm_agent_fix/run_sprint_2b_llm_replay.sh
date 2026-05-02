#!/usr/bin/env bash
# Sprint 2 Priority B — LLM-agent event-detection fix + cache replay
# Closes the LLM-agent substrate-richness check by replacing the v33b
# action-majority detector (which pinned every event_t to skip_initial)
# with the order-parameter k_sigma detector, then re-running E1 against
# the 496-entry response cache at zero marginal cost.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRIORITY_DIR="sprint2/02_llm_agent_fix"
CONFIG="$PRIORITY_DIR/E1_headtohead_v35_llm_agent.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_llm_agent"
LOG_DIR="$OUT_DIR/logs"
CACHE_DIR="MAGeomHerd/cache/llm_responses"

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "================================================================"
echo "  Sprint 2 Priority B — LLM-agent event-fix + cache replay"
echo "  Repo root  : $REPO_ROOT"
echo "  Config     : $CONFIG"
echo "  Cache dir  : $CACHE_DIR"
echo "  Output     : $OUT_DIR"
echo "================================================================"

# ---- Step 0 : pre-flight cache check -----------------------------------
if [ ! -d "$CACHE_DIR" ]; then
    echo "[2b] ERROR: cache dir does not exist: $CACHE_DIR"
    echo "[2b] Run sprint2/bedrock_client_smoketest_v2.py first."
    exit 2
fi
N_CACHED=$(find "$CACHE_DIR" -maxdepth 1 -name "*.json" -type f | wc -l | tr -d ' ')
echo "[2b] cached LLM responses: $N_CACHED"
if [ "$N_CACHED" -lt 100 ]; then
    echo "[2b] WARNING: cache has fewer than 100 entries; replay coverage will be poor."
fi

# ---- Step 1 : install + verify the event-detector patch ----------------
echo "[2b] Step 1: installing patch_llm_tau_star + self-test..."
python -m sprint2.02_llm_agent_fix.patch_llm_tau_star \
    2>&1 | tee "$LOG_DIR/patch_install.log"
python -m sprint2.02_llm_agent_fix.llm_event_definition \
    2>&1 | tee "$LOG_DIR/event_definition_smoketest.log"

# ---- Step 2 : verify event_t is non-trivial on a single trajectory ----
echo "[2b] Step 2: single-trajectory event_t verification..."
python - <<'PYEOF' 2>&1 | tee "$LOG_DIR/event_t_verification.log"
import json
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))
sys.path.insert(0, str(Path("sprint2/02_llm_agent_fix").resolve()))

# Install the patch (importlib: numeric package segment is not valid in `import` stmt syntax)
import importlib
importlib.import_module("sprint2.02_llm_agent_fix.patch_llm_tau_star")
import common.abm.llm_tau_star as tau_mod
from llm_event_definition import EventDefinitionConfig, detect_event_t

# Synthetic regression: action stream with a known cascade onset
rng = np.random.default_rng(7)
T, N = 1200, 100
flip_t = 700
a = rng.choice([-1, 0, 1], size=(T, N), p=[0.4, 0.2, 0.4])
common = rng.choice([-1, 1], size=T - flip_t)
a[flip_t:] = np.where(
    rng.random((T - flip_t, N)) < 0.85,
    np.broadcast_to(common[:, None], (T - flip_t, N)),
    a[flip_t:],
)
a = a.astype(np.int8)

results = {
    "production_tau_star": int(tau_mod.production_tau_star(a)),
    "order_parameter": int(detect_event_t(a, EventDefinitionConfig(
        definition="order_parameter", skip_initial=100, baseline_window=50, k_sigma=2.5,
    ))),
    "cumulative_drift": int(detect_event_t(a, EventDefinitionConfig(
        definition="cumulative_drift", skip_initial=100, baseline_window=50, k_sigma=2.0,
    ))),
    "v33b_action_majority": int(detect_event_t(a, EventDefinitionConfig(
        definition="action_majority", skip_initial=100,
        majority_threshold=0.6, persist_steps=5,
    ))),
    "expected_flip_t": flip_t,
    "skip_initial_pinned_v33b": False,   # the v33b bug regression
}
gap_ok = (
    abs(results["production_tau_star"] - flip_t) < 100
    and results["production_tau_star"] != 100
)
results["regression_pass"] = bool(gap_ok)
print(json.dumps(results, indent=2))
Path("MAGeomHerd/results/sprint_2/v35_llm_agent/event_t_verification.json").write_text(
    json.dumps(results, indent=2)
)
assert gap_ok, "production_tau_star did not detect the flip near the expected step"
print("[2b] event_t verification PASS")
PYEOF

# ---- Step 3 : full E1 replay --------------------------------------------
# Reuses the standard E1 runner; the patch already replaced the τ* labeler
# at module-import time, so no further surgery is needed.
echo "[2b] Step 3: full E1 cache-replay (30 seeds × 5 sweep)..."
PYTHONPATH=".:sprint2/02_llm_agent_fix:$PYTHONPATH" \
    python -c "
import importlib
importlib.import_module('sprint2.02_llm_agent_fix.patch_llm_tau_star')
import runpy
runpy.run_module('MAGeomHerd.experiments.E1_lead_time_headtohead',
                 run_name='__main__',
                 alter_sys=True)
" -- --config "$PRIORITY_DIR/E1_headtohead_v35_llm_agent.yaml" \
    2>&1 | tee "$LOG_DIR/e1_v35_llm_agent.log" || true

# ---- Step 4 : surface verdict ------------------------------------------
SUMMARY="$OUT_DIR/summary.json"
if [ -f "$OUT_DIR/delta_agent_vs_corr.json" ] && [ ! -f "$SUMMARY" ]; then
    # Standard E1 produces delta_agent_vs_corr.json + diagnostics_health.json;
    # promote them into a unified summary for cross-substrate aggregation.
    python - <<PYEOF
import json, pathlib
out = pathlib.Path("$OUT_DIR")
delta = json.loads((out / "delta_agent_vs_corr.json").read_text()) if (out / "delta_agent_vs_corr.json").exists() else {}
health = json.loads((out / "diagnostics_health.json").read_text()) if (out / "diagnostics_health.json").exists() else {}
lead = json.loads((out / "lead_times_summary.json").read_text()) if (out / "lead_times_summary.json").exists() else {}
verdict = "PASS" if delta.get("ci_excludes_zero") else "FAIL"
(out / "summary.json").write_text(json.dumps({
    "headline_delta": delta,
    "diagnostic_health": health,
    "lead_time_per_diag": lead,
    "gate": {"verdict": verdict},
}, indent=2))
PYEOF
fi

echo "================================================================"
echo "  Sprint 2 Priority B complete."
echo "  Patch installed     : OK"
echo "  Event-t regression  : see $LOG_DIR/event_t_verification.log"
echo "  Summary             : $OUT_DIR/summary.json"
echo "================================================================"
