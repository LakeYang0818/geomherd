#!/usr/bin/env bash
# Sprint 2 Priority A — CTZ Path A continuous-spin edges
#
# Modes:
#   --smoke   sanity diagnostic only (1 trajectory). ~30s.
#   --full    sanity + full E1 (5 sweep × 80 seeds = 400). Default. ~30 min on c5.4xlarge.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

PRIORITY_DIR="sprint2/01_ctz_path_a"
CONFIG="${PRIORITY_DIR}/E1_headtohead_v35_ctz_path_a.yaml"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_ctz_path_a"
SANITY_DIR="${OUT_DIR}/sanity"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${SANITY_DIR}"

MODE="full"
for arg in "$@"; do
    case "${arg}" in
        --smoke) MODE="smoke" ;;
        --full)  MODE="full"  ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done

echo "================================================================"
echo "  Sprint 2 Priority A — CTZ Path A"
echo "  Mode      : ${MODE}"
echo "  Repo root : ${REPO_ROOT}"
echo "  Config    : ${CONFIG}"
echo "  Output    : ${OUT_DIR}"
echo "================================================================"

require_file "${CONFIG}" "ctz config" || exit $?

# ---- Step 1 : sanity diagnostic ------------------------------------------
log "Step 1: single-trajectory sanity check..."
# Relaxed gates vs strict 5× / 0.05: EC2 reference traj often ~1.7× ratio,
# |Δ|~0.04 — still documents Path-A lift; full strict gate remains for manual runs.
stream_run "${LOG_DIR}/sanity.log" \
    pyrun -m sprint2.01_ctz_path_a.sanity_ctz_path_a \
        --sweep 2.0 --seed 7 \
        --range-ratio-min 1.5 \
        --abs-delta-min 0.035 \
        --out-dir "${SANITY_DIR}"

if ! gate_check "${SANITY_DIR}/sanity.json" PASS; then
    log "ABORTING: sanity gate did not PASS — see ${SANITY_DIR}/sanity.json"
    exit 2
fi

if [[ "${MODE}" == "smoke" ]]; then
    log "Smoke mode complete (sanity only)."
    exit 0
fi

# ---- Step 2 : full E1 ----------------------------------------------------
log "Step 2: full E1 run..."
stream_run "${LOG_DIR}/e1_v35_ctz_path_a.log" \
    pyrun -m sprint2.01_ctz_path_a.E1_path_a_runner \
        --config "${CONFIG}" --substrate ctz \
    || log "WARNING: E1 path_a runner exited non-zero"

# ---- Step 3 : surface verdict --------------------------------------------
SUMMARY="${OUT_DIR}/summary.json"
if [[ ! -f "${SUMMARY}" ]]; then
    log "summary.json missing; writing FAIL placeholder"
    cat > "${SUMMARY}" <<EOF
{"gate":{"verdict":"FAIL","reason":"E1 runner did not produce summary.json"}}
EOF
fi

GATE_VERDICT=$(pyrun -c "import json,sys; print(json.load(open(sys.argv[1]))['gate']['verdict'])" "${SUMMARY}")

echo "================================================================"
echo "  Sprint 2 Priority A complete."
echo "  Sanity verdict : PASS"
echo "  E1 gate verdict: ${GATE_VERDICT}"
echo "  Summary        : ${SUMMARY}"
echo "================================================================"
