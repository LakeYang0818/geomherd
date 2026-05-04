#!/usr/bin/env bash
# Sprint 2 Priority D — 13F real-data retrospective (qualitative panel only).
#
# Modes:
#   --smoke   ingest 4 seed CIKs offline, build a tiny graph, plot. ~1 min.
#   --full    ingest top-200, build graph 1998Q1–2025Q4, plot panel. Default. ~15 min.
#
# Per masterplan §24, NO main-text claim derives from this. App. realdata only.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

PRIORITY_DIR="sprint2/04_realdata"
INGEST_DIR="MAGeomHerd/data/realdata/13f"
GRAPH_DIR="MAGeomHerd/data/realdata/fund_graph"
OUT_DIR="MAGeomHerd/results/sprint_2/v35_realdata"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${INGEST_DIR}" "${GRAPH_DIR}" "${OUT_DIR}" "${LOG_DIR}"

MODE="full"
OFFLINE_FLAG=()
for arg in "$@"; do
    case "${arg}" in
        --smoke) MODE="smoke"; OFFLINE_FLAG+=("--offline") ;;
        --full)  MODE="full" ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done
if [[ "${SPRINT2_OFFLINE:-0}" = "1" ]]; then
    OFFLINE_FLAG+=("--offline")
    log "OFFLINE mode forced via SPRINT2_OFFLINE=1"
fi

echo "================================================================"
echo "  Sprint 2 Priority D — 13F real-data retrospective"
echo "  Mode       : ${MODE}"
echo "  Ingest dir : ${INGEST_DIR}"
echo "  Graph dir  : ${GRAPH_DIR}"
echo "  Output     : ${OUT_DIR}"
echo "================================================================"

# Pre-flight: HTTPS reachability to SEC EDGAR (informational only — offline mode skips).
if [[ "${MODE}" == "full" && ${#OFFLINE_FLAG[@]} -eq 0 ]]; then
    if pyrun -c "
import socket
socket.setdefaulttimeout(5)
socket.gethostbyname('www.sec.gov')
print('sec_edgar_dns_ok')
" 2>&1 | grep -q sec_edgar_dns_ok; then
        log "SEC EDGAR DNS OK"
    else
        log "WARNING: SEC EDGAR not reachable; consider --smoke or SPRINT2_OFFLINE=1"
    fi
fi

# ---- Step 1 : 13F ingest -------------------------------------------------
log "Step 1: 13F ingest..."
# Bash 3.2 + set -u: empty "${OFFLINE_FLAG[@]}" is "unbound"; use conditional expansion.
stream_run "${LOG_DIR}/ingest.log" \
    pyrun -m sprint2.04_realdata.sec_13f_ingest \
        --out-dir "${INGEST_DIR}" ${OFFLINE_FLAG[@]+"${OFFLINE_FLAG[@]}"}

# ---- Step 2 : fund graph + κ̄_OR ----------------------------------------
log "Step 2: fund agent graph + κ̄_OR..."
stream_run "${LOG_DIR}/fund_graph.log" \
    pyrun -m sprint2.04_realdata.fund_graph \
        --in-dir "${INGEST_DIR}" --out-dir "${GRAPH_DIR}"

# ---- Step 3 : retrospective panel ----------------------------------------
log "Step 3: G1 retrospective panel..."
stream_run "${LOG_DIR}/retrospective.log" \
    pyrun -m sprint2.04_realdata.G1_realdata_retrospective \
        --history "${GRAPH_DIR}/kappa_bar_history.json" \
        --out-dir "${OUT_DIR}"

# ---- Step 4 : surface summary --------------------------------------------
if [[ -f "${OUT_DIR}/retrospective.json" ]]; then
    cp -f "${OUT_DIR}/retrospective.json" "${OUT_DIR}/summary.json"
fi
if [[ ! -f "${OUT_DIR}/summary.json" ]]; then
    cat > "${OUT_DIR}/summary.json" <<EOF
{"gate":{"verdict":"PENDING","reason":"realdata is qualitative — no main-text gate"}}
EOF
fi

echo "================================================================"
echo "  Sprint 2 Priority D complete."
echo "  Mode                : ${MODE}"
echo "  Retrospective panel : ${OUT_DIR}/retrospective.png"
echo "  Summary             : ${OUT_DIR}/summary.json"
echo "  NOTE: qualitative panel only — no main-text claim."
echo "================================================================"
