#!/usr/bin/env bash
# Sprint 2 Priority C — Vicsek out-of-domain lead-time
#
# Modes:
#   --smoke   2 η × 2 seeds × T=400 (≤4 trajectories, ≤2 minutes wall). Verifies pipeline.
#   --full    full grid from yaml (5 η × 20 seeds = 100 trajectories, T=1500). Default.
#
# Fixes vs prior:
#   * Adds explicit smoke mode so failures surface in seconds.
#   * Forces line-buffered stdout in the python child so users see progress in real time.
#   * Caps n_workers from host RAM (already implemented in D6_vicsek_lead_time, but we
#     also export VICSEK_MAX_TRAJ for smoke mode to truly cap the workload).
#   * Always writes summary.json — including a synthetic FAIL summary if the worker
#     pool yields zero rows, so Priority E aggregator does not silently drop Vicsek.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

PRIORITY_DIR="sprint2/03_vicsek"
CONFIG="${PRIORITY_DIR}/vicsek_lead_time.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_vicsek"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

MODE="full"
EXTRA_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --smoke)
            MODE="smoke"
            EXTRA_ARGS+=("--max-trajectories" "4" "--n-workers" "1" "--quick-budget" "400")
            ;;
        --full)  MODE="full"  ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done

echo "================================================================"
echo "  Sprint 2 Priority C — Vicsek lead-time"
echo "  Mode      : ${MODE}"
echo "  Repo root : ${REPO_ROOT}"
echo "  Config    : ${CONFIG}"
echo "  Output    : ${OUT_DIR}"
echo "================================================================"

require_file "${CONFIG}" "vicsek config" || exit $?

# Pre-flight: ensure required modules import (catches PYTHONPATH issues fast).
log "preflight: importing common.abm.vicsek + agent_graph"
ensure_python_path
"${PYTHON:-python3}" -u -c "
import common.abm.vicsek as v
import common.geometry.agent_graph as g
print('vicsek+agent_graph imports OK')
"

# Stream Vicsek output line-buffered. The module already calls
# sys.stdout.reconfigure(line_buffering=True), but we belt-and-suspenders with PYTHONUNBUFFERED.
export PYTHONUNBUFFERED=1

stream_run "${LOG_DIR}/vicsek_lead_time.log" \
    pyrun -m sprint2.03_vicsek.D6_vicsek_lead_time --config "${CONFIG}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    || log "WARNING: D6_vicsek_lead_time exited non-zero"

# Always-write summary fallback ------------------------------------------------
SUMMARY="${OUT_DIR}/summary.json"
if [[ ! -f "${SUMMARY}" ]]; then
    log "summary.json missing; writing FAIL placeholder"
    cat > "${SUMMARY}" <<EOF
{
  "gate": {"verdict": "FAIL", "reason": "vicsek pipeline did not produce summary.json"},
  "auroc": null,
  "auroc_ci": [null, null],
  "mode": "${MODE}"
}
EOF
fi

# Headline AUROC in the manuscript uses ``at_event`` rescoring, not the legacy
# ``max`` rule in v35_vicsek/summary.json. Regenerate whenever per_trajectory
# exists, and keep paper/auto in sync (preflight T3).
RESCORE_DIR="MAGeomHerd/results/sprint_2/v35_vicsek_rescore"
if [[ -f "${OUT_DIR}/per_trajectory.json" ]]; then
    log "vicsek_rescore.py → ${RESCORE_DIR} (then paper/auto/vicsek_rescore_macros.tex)"
    pyrun "${REPO_ROOT}/scripts/vicsek_rescore.py" \
        --per-traj-json "${OUT_DIR}/per_trajectory.json" \
        --out-dir "${RESCORE_DIR}" \
        --eta-critical 1.6 \
        --abm-headline-auroc 0.91 --abm-ci 0.88 0.94
    cp "${RESCORE_DIR}/vicsek_rescore_macros.tex" "${REPO_ROOT}/paper/auto/vicsek_rescore_macros.tex"
fi

GATE_VERDICT=$(pyrun -c "import json,sys; print(json.load(open(sys.argv[1]))['gate']['verdict'])" "${SUMMARY}")
AUROC_VICSEK="n/a"
if [[ -f "${OUT_DIR}/auroc_vs_abm.json" ]]; then
    AUROC_VICSEK=$(pyrun -c "
import json,sys
d = json.load(open(sys.argv[1]))
v = d.get('auroc_vicsek')
print('null' if v is None else f'{v:.3f}')
" "${OUT_DIR}/auroc_vs_abm.json")
fi

echo "================================================================"
echo "  Sprint 2 Priority C complete."
echo "  Mode               : ${MODE}"
echo "  Verdict            : ${GATE_VERDICT}"
echo "  Vicsek AUROC       : ${AUROC_VICSEK}"
echo "  ABM headline AUROC : 0.91"
echo "  Summary            : ${SUMMARY}"
echo "================================================================"
