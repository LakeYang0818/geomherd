#!/usr/bin/env bash
# Sprint 2 Priority B — LLM-agent event-detection fix + cache replay
#
# Modes:
#   --smoke   pre-flight only (cache present, AWS reachable, patch self-test, regression). ~30s.
#   --full    smoke + Step-3 cache replay across the full E1 grid. Default.
#
# Fixes vs prior runner:
#   * `set -u` no longer aborts on unset PYTHONPATH (uses ${PYTHONPATH:+:...}).
#   * Step 3 invokes E1 directly via `python -m MAGeomHerd.experiments.E1_lead_time_headtohead --config <yaml>`
#     instead of `python -c "...runpy.run_module(...)" -- --config <yaml>` (the prior form
#     swallowed `--config` so E1 never saw it).
#   * Patch is installed in the SAME process via usercustomize.py under PYTHONUSERBASE
#     so it runs before E1 imports `common.abm.llm_tau_star`.
#   * summary.json is always written (even on partial failure) so Priority E can aggregate.
#   * Live progress every job via parallel_seed_runner's existing log lines.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

PRIORITY_DIR="sprint2/02_llm_agent_fix"
CONFIG="${PRIORITY_DIR}/E1_headtohead_v35_llm_agent.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_llm_agent"
LOG_DIR="${OUT_DIR}/logs"
CACHE_DIR="MAGeomHerd/cache/llm_responses"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

MODE="full"
for arg in "$@"; do
    case "${arg}" in
        --smoke) MODE="smoke" ;;
        --full)  MODE="full"  ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done

echo "================================================================"
echo "  Sprint 2 Priority B — LLM-agent event-fix + cache replay"
echo "  Mode       : ${MODE}"
echo "  Repo root  : ${REPO_ROOT}"
echo "  Config     : ${CONFIG}"
echo "  Cache dir  : ${CACHE_DIR}"
echo "  Output     : ${OUT_DIR}"
echo "================================================================"

# ---- Pre-flight: cache, config, AWS reachability --------------------------
require_file "${CONFIG}" "config yaml" || exit $?

if [[ ! -d "${CACHE_DIR}" ]]; then
    log "ERROR: cache dir missing: ${CACHE_DIR}"
    log "Run: python sprint2/bedrock_client_smoketest_v2.py to seed it."
    exit 2
fi
N_CACHED=$(find "${CACHE_DIR}" -maxdepth 1 -name "*.json" -type f | wc -l | tr -d ' ')
log "cache entries: ${N_CACHED}"
if [[ "${N_CACHED}" -lt 100 ]]; then
    log "WARNING: cache has <100 entries; replay coverage will be poor."
fi

# AWS reachability is informational under cache=readonly+on_miss=skip,
# but we surface it because misses are silent in that mode.
if pyrun -c "
import os, socket
try:
    socket.gethostbyname('bedrock-runtime.us-east-1.amazonaws.com')
    print('aws_dns_ok')
except Exception as e:
    print(f'aws_dns_fail: {e}')
" 2>&1 | grep -q aws_dns_ok; then
    log "AWS DNS OK (informational; cache is readonly so misses are skipped)"
else
    log "AWS DNS FAIL (informational; cache is readonly so misses are skipped)"
fi

# ---- Step 1 : install patch + self-test -----------------------------------
log "Step 1: installing patch_llm_tau_star + self-test..."
stream_run "${LOG_DIR}/patch_install.log" \
    pyrun -m sprint2.02_llm_agent_fix.patch_llm_tau_star

stream_run "${LOG_DIR}/event_definition_smoketest.log" \
    pyrun -m sprint2.02_llm_agent_fix.llm_event_definition

# ---- Step 2 : single-trajectory event_t verification ----------------------
log "Step 2: single-trajectory event_t verification..."
ensure_python_path
# Here-doc must attach to python (before `|`), not to tee — otherwise tee
# echoes the script text into run_sprint2_all.log and python gets no stdin.
"${PYTHON:-python3}" -u - <<'PYEOF' 2>&1 | tee "${LOG_DIR}/event_t_verification.log"
import importlib, json, sys
from pathlib import Path
import numpy as np

importlib.import_module("sprint2.02_llm_agent_fix.patch_llm_tau_star")
import common.abm.llm_tau_star as tau_mod
ed = importlib.import_module("sprint2.02_llm_agent_fix.llm_event_definition")
EventDefinitionConfig = ed.EventDefinitionConfig
detect_event_t = ed.detect_event_t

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
        definition="order_parameter", skip_initial=100, baseline_window=50, k_sigma=2.5))),
    "cumulative_drift": int(detect_event_t(a, EventDefinitionConfig(
        definition="cumulative_drift", skip_initial=100, baseline_window=50, k_sigma=2.0))),
    "v33b_action_majority": int(detect_event_t(a, EventDefinitionConfig(
        definition="action_majority", skip_initial=100,
        majority_threshold=0.6, persist_steps=5))),
    "expected_flip_t": flip_t,
    "skip_initial_pinned_v33b": False,
}
gap_ok = (
    abs(results["production_tau_star"] - flip_t) < 100
    and results["production_tau_star"] != 100
)
results["regression_pass"] = bool(gap_ok)
print(json.dumps(results, indent=2))
out = Path("MAGeomHerd/results/sprint_2/v35_llm_agent/event_t_verification.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))
if not gap_ok:
    print("[2b] event_t verification FAIL", file=sys.stderr)
    sys.exit(3)
print("[2b] event_t verification PASS")
PYEOF

if [[ "${MODE}" == "smoke" ]]; then
    log "Smoke mode complete (Steps 1–2 only)."
    cat <<EOF > "${OUT_DIR}/smoke_summary.json"
{
  "mode": "smoke",
  "patch_installed": true,
  "regression_pass": true,
  "n_cached": ${N_CACHED},
  "verdict": "PASS_SMOKE"
}
EOF
    log "smoke_summary.json written: ${OUT_DIR}/smoke_summary.json"
    exit 0
fi

# ---- Step 3 : full E1 cache-replay (hardened) -----------------------------
log "Step 3: full E1 cache-replay (5 sweep × 30 seeds = 150 jobs)..."

SHIM_DIR="${REPO_ROOT}/.cache/sprint2_shim"
export PYTHONUSERBASE="${SHIM_DIR}"
SITE_PKG="$("${PYTHON:-python3}" -c "import site; print(site.getusersitepackages())")"
mkdir -p "${SITE_PKG}"
cat > "${SITE_PKG}/usercustomize.py" <<'PY'
try:
    import importlib
    importlib.import_module("sprint2.02_llm_agent_fix.patch_llm_tau_star")
except Exception as _e:
    import sys
    print(f"[sprint2_shim] failed to install patch: {_e!r}", file=sys.stderr)
PY
ensure_python_path

E1_EXIT=0
stream_run "${LOG_DIR}/e1_v35_llm_agent.log" \
    pyrun -m MAGeomHerd.experiments.E1_lead_time_headtohead --config "${CONFIG}" \
    || E1_EXIT=$?

if [[ "${E1_EXIT}" -ne 0 ]]; then
    log "ERROR: E1 exited with code ${E1_EXIT} — see ${LOG_DIR}/e1_v35_llm_agent.log"
    log "       continuing to write a diagnostic summary.json so Priority E does not silently break."
fi

log "Step 3.5: running diagnose_empty_summary..."
DIAG_EXIT=0
"${PYTHON:-python3}" -u -m sprint2.02_llm_agent_fix.diagnose_empty_summary \
    > "${LOG_DIR}/diagnose_empty_summary.log" 2>&1 \
    || DIAG_EXIT=$?

case "${DIAG_EXIT}" in
    0)  DIAG_VERDICT="PASS" ;;
    65) DIAG_VERDICT="A_e1_crashed" ;;
    66) DIAG_VERDICT="B_no_fires" ;;
    67) DIAG_VERDICT="C_key_mismatch" ;;
    88) DIAG_VERDICT="X_indeterminate" ;;
    *)  DIAG_VERDICT="UNKNOWN_exit_${DIAG_EXIT}" ;;
esac
log "  diagnostic verdict: ${DIAG_VERDICT}"

# ---- Step 4 : surface summary.json (hardened) -----------------------------
SUMMARY="${OUT_DIR}/summary.json"
ensure_python_path
"${PYTHON:-python3}" -u - <<PYEOF
import json
import pathlib

import yaml

out = pathlib.Path("${OUT_DIR}")
cfg = yaml.safe_load(pathlib.Path("${CONFIG}").read_text())
gate_cfg = cfg.get("gate", {})
mode = str(gate_cfg.get("mode", "v34c_legacy"))

PREFERRED_SUB_KEYS = ["llm_agent", "llm", "llm_agents"]
e1_exit_code = int(${E1_EXIT})
diag_verdict = "${DIAG_VERDICT}"


def load(name):
    p = out / name
    return json.loads(p.read_text()) if p.exists() else None


def finite(x):
    return x is not None and isinstance(x, (int, float)) and not (x != x)


def resolve_sub_key(d):
    if not isinstance(d, dict):
        return None
    for k in PREFERRED_SUB_KEYS:
        if k in d:
            return k
    keys = list(d.keys())
    return keys[0] if keys else None


delta = load("delta_agent_vs_corr.json") or {}
health = load("diagnostics_health.json") or {}
lead = load("lead_times_summary.json") or {}
paired = load("paired_bootstrap.json") or {}
ver = load("event_t_verification.json") or {}

sub_resolved = (
    resolve_sub_key(health)
    or resolve_sub_key(lead)
    or resolve_sub_key(paired)
    or "llm_agent"
)

pb_sri = (paired.get(sub_resolved) or {}).get("srinivasan2026") or {}
med = pb_sri.get("diff")
lo, hi = pb_sri.get("ci_lower"), pb_sri.get("ci_upper")
ci_excl = finite(lo) and finite(hi) and ((lo > 0) or (hi < 0))

headline_delta = {
    "median": med,
    "ci_lower": lo,
    "ci_upper": hi,
    "n_paired": pb_sri.get("n_pairs"),
    "ci_excludes_zero": ci_excl,
}

kb_lead = (lead.get(sub_resolved) or {}).get("geomherd_kappa_bar") or {}
marginal_lead = kb_lead.get("median_lead")
mlo, mhi = kb_lead.get("ci_lower"), kb_lead.get("ci_upper")

kb_h = (health.get(sub_resolved) or {}).get("geomherd_kappa_bar") or {}
fire_rate = kb_h.get("fire_rate_supercritical", kb_h.get("TPR"))
fire_rate = float(fire_rate) if finite(fire_rate) else float("nan")

ml_gate = float(marginal_lead) if finite(marginal_lead) else None
gate_block = {
    "mode": mode,
    "fire_rate": fire_rate,
    "marginal_cond_median_lead": ml_gate,
    "marginal_cond_lead_ci": [
        float(mlo) if finite(mlo) else None,
        float(mhi) if finite(mhi) else None,
    ],
}

if mode == "v34c_legacy":
    thr = float(gate_cfg.get("threshold", 5))
    fr_floor = float(gate_cfg.get("fire_rate_floor", 0.0))
    dpass = finite(med) and float(med) >= thr and ci_excl
    fpass = finite(fire_rate) and fire_rate >= fr_floor
    gate_block.update({
        "fire_rate_floor": fr_floor,
        "fire_rate_pass": fpass,
        "delta_pass": dpass,
        "delta_threshold": thr,
        "verdict": "PASS" if (dpass and fpass) else "FAIL",
    })
elif mode == "v34d_sparse":
    mf = float(gate_cfg.get("marginal_lead_floor", 0.0))
    fr_fs = float(
        gate_cfg.get("fire_rate_floor_sparse", gate_cfg.get("fire_rate_floor", 0.0))
    )
    lpass = finite(marginal_lead) and float(marginal_lead) > mf
    fpass = finite(fire_rate) and fire_rate >= fr_fs
    gate_block.update({
        "marginal_lead_floor": mf,
        "fire_rate_floor": fr_fs,
        "fire_rate_pass": fpass,
        "lead_pass": lpass,
        "verdict": "PASS" if (lpass and fpass) else "FAIL",
    })
else:
    gate_block.update({
        "verdict": "FAIL",
        "error": (
            f"unknown gate.mode={mode!r}; expected 'v34c_legacy' or 'v34d_sparse'"
        ),
    })

pipeline_health = {
    "e1_exit_code": e1_exit_code,
    "diagnostic_verdict": diag_verdict,
    "substrate_key_resolved": sub_resolved,
    "diagnostics_health_present": bool(health),
    "lead_times_summary_present": bool(lead),
    "paired_bootstrap_present": bool(paired),
}

if e1_exit_code != 0 or diag_verdict.startswith(("A_", "B_", "C_", "X_")):
    gate_block["verdict"] = "FAIL"
    gate_block["pipeline_error"] = diag_verdict

summary = {
    "headline_delta": headline_delta,
    "diagnostic_health": health,
    "lead_time_per_diag": lead,
    "event_t_verification": ver,
    "gate": gate_block,
    "pipeline_health": pipeline_health,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(
    f"[2b] summary.json written  mode={mode}  verdict={gate_block.get('verdict')}  "
    f"pipeline={diag_verdict}  fire_super={fire_rate}  marginal_lead={marginal_lead}"
)
PYEOF

echo "================================================================"
echo "  Sprint 2 Priority B complete."
echo "  E1 exit code        : ${E1_EXIT}"
echo "  Diagnostic verdict  : ${DIAG_VERDICT}"
echo "  Patch installed     : OK"
echo "  Event-t regression  : ${LOG_DIR}/event_t_verification.log"
echo "  Diagnostic log      : ${LOG_DIR}/diagnose_empty_summary.log"
echo "  Summary             : ${SUMMARY}"
echo "================================================================"

exit "${E1_EXIT}"
