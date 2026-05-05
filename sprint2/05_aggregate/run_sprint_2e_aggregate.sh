#!/usr/bin/env bash
# Sprint 2 / Priority E — cross-substrate aggregation + manuscript sync
#
# Modes:
#   --smoke   run E1b aggregator only; skip data.md / main.tex updates.
#   --full    full pipeline: aggregator + data.md update + main.tex macro update. Default.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/MAGeomHerd/results/sprint_2}"
DATA_MD="${DATA_MD:-${REPO_ROOT}/data.md}"
MAIN_TEX="${MAIN_TEX:-${REPO_ROOT}/paper/main.tex}"
mkdir -p "${RESULTS_DIR}"

if [[ ! -f "${DATA_MD}" && -f "${REPO_ROOT}/DATA_SHEET.md" ]]; then
    DATA_MD="${REPO_ROOT}/DATA_SHEET.md"
fi

MODE="full"
for arg in "$@"; do
    case "${arg}" in
        --smoke) MODE="smoke" ;;
        --full)  MODE="full"  ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done

echo "================================================================"
echo "  Sprint 2 / Priority E — aggregation + manuscript sync"
echo "  Mode          : ${MODE}"
echo "  RESULTS_DIR   : ${RESULTS_DIR}"
echo "  DATA_MD       : ${DATA_MD}"
echo "  MAIN_TEX      : ${MAIN_TEX}"
echo "----------------------------------------------------------------"
echo "Per-substrate input availability:"
for sub in v35_ctz_path_a v35_llm_agent v35_vicsek v35_realdata; do
    f="${RESULTS_DIR}/${sub}/summary.json"
    if [[ -f "${f}" ]]; then echo "    [READY]   ${sub}/summary.json"
    else echo "    [PENDING] ${sub}/summary.json"; fi
done
echo "----------------------------------------------------------------"

# Step 1 — aggregator
log "[1/3] running E1b_cross_substrate.py ..."
pyrun "${SCRIPT_DIR}/E1b_cross_substrate.py" --out-dir "${RESULTS_DIR}"

if [[ ! -f "${RESULTS_DIR}/cross_substrate_summary.json" ]]; then
    log "ERROR: cross_substrate_summary.json was not emitted"
    exit 1
fi

if [[ "${MODE}" == "smoke" ]]; then
    log "Smoke mode: skipping data.md / main.tex updates"
    exit 0
fi

# Step 2 — data.md
if [[ -f "${DATA_MD}" ]]; then
    log "[2/3] updating data.md ..."
    pyrun "${SCRIPT_DIR}/update_data_md.py" \
        --data-md "${DATA_MD}" \
        --summary "${RESULTS_DIR}/cross_substrate_summary.json"
else
    log "[2/3] SKIP: data.md not found at ${DATA_MD}"
fi

# Step 3 — main.tex
if [[ -f "${MAIN_TEX}" ]]; then
    log "[3/3] updating main.tex macro block ..."
    pyrun "${SCRIPT_DIR}/update_main_tex_macros.py" \
        --main-tex "${MAIN_TEX}" \
        --summary "${RESULTS_DIR}/cross_substrate_summary.json"
else
    log "[3/3] SKIP: main.tex not found at ${MAIN_TEX}"
fi

echo "================================================================"
echo "  Sprint 2 / Priority E — DONE (${MODE})"
echo "  cross_substrate_summary.json : ${RESULTS_DIR}/cross_substrate_summary.json"
echo "================================================================"
