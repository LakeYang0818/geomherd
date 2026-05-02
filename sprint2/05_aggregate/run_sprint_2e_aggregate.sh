#!/usr/bin/env bash
# =============================================================================
# Sprint 2 / Priority E — cross-substrate aggregation + manuscript sync
#
# Runs (in order):
#   1) E1b_cross_substrate.py   — pools per-substrate Sprint 2 outputs
#                                 into  cross_substrate_summary.json,
#                                 sprint2_decision.json, table.tex,
#                                 data_md_patch.md, main_tex_macros_patch.tex.
#   2) update_data_md.py         — merges realized numbers into data.md
#                                 (idempotent, in place).
#   3) update_main_tex_macros.py — rewrites the paper/main.tex macro block
#                                 (idempotent, in place).
#
# Idempotency: re-running this script after a fresher Sprint 2 priority
# run cleanly overwrites both the data.md sentinel block and the main.tex
# sentinel block. Existing prose / tables are never touched.
#
# Required inputs (must exist before this runs):
#   MAGeomHerd/results/E1_v34c_cws_scale2/                    (Sprint 1.5c)
#   MAGeomHerd/results/sprint_2/v35_ctz_path_a/summary.json   (Priority A)
#   MAGeomHerd/results/sprint_2/v35_llm_agent/summary.json    (Priority B)
#   MAGeomHerd/results/sprint_2/v35_vicsek/summary.json       (Priority C)
#   MAGeomHerd/results/sprint_2/v35_realdata/summary.json     (Priority D)
#
# Missing inputs:
#   The aggregator records "pending" without inventing numbers; data.md
#   leaves [ASSUMED] markers in place; main.tex leaves assumed macros in
#   place and emits a "% pending" comment in the sentinel block.
# =============================================================================

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/MAGeomHerd/results/sprint_2}"
DATA_MD="${DATA_MD:-${REPO_ROOT}/data.md}"
MAIN_TEX="${MAIN_TEX:-${REPO_ROOT}/paper/main.tex}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PY="${PYTHON:-python3}"

mkdir -p "${RESULTS_DIR}"

# ---- preflight diagnostic ---------------------------------------------------
echo "================================================================"
echo "Sprint 2 / Priority E — aggregation + manuscript sync"
echo "================================================================"
echo "  REPO_ROOT     = ${REPO_ROOT}"
echo "  RESULTS_DIR   = ${RESULTS_DIR}"
echo "  DATA_MD       = ${DATA_MD}"
echo "  MAIN_TEX      = ${MAIN_TEX}"
echo "  PY            = ${PY}"
echo "----------------------------------------------------------------"
echo "Per-substrate input availability:"
for sub in v35_ctz_path_a v35_llm_agent v35_vicsek v35_realdata; do
    f="${RESULTS_DIR}/${sub}/summary.json"
    if [[ -f "${f}" ]]; then
        echo "    [READY]   ${sub}/summary.json"
    else
        echo "    [PENDING] ${sub}/summary.json (gate verdict will be PENDING)"
    fi
done
echo "----------------------------------------------------------------"

# ---- 1) E1b cross-substrate aggregation --------------------------------------
echo "[1/3] running E1b_cross_substrate.py ..."
"${PY}" "${SCRIPT_DIR}/E1b_cross_substrate.py" \
    --out-dir "${RESULTS_DIR}"

if [[ ! -f "${RESULTS_DIR}/cross_substrate_summary.json" ]]; then
    echo "ERROR: cross_substrate_summary.json was not emitted. Aborting."
    exit 1
fi

# ---- 2) data.md update -------------------------------------------------------
if [[ -f "${DATA_MD}" ]]; then
    echo "[2/3] updating data.md ..."
    "${PY}" "${SCRIPT_DIR}/update_data_md.py" \
        --data-md "${DATA_MD}" \
        --summary "${RESULTS_DIR}/cross_substrate_summary.json"
else
    echo "[2/3] SKIP: data.md not found at ${DATA_MD}"
    echo "       (set DATA_MD=/path/to/data.md to enable)"
fi

# ---- 3) main.tex macro update ------------------------------------------------
if [[ -f "${MAIN_TEX}" ]]; then
    echo "[3/3] updating main.tex macro block ..."
    "${PY}" "${SCRIPT_DIR}/update_main_tex_macros.py" \
        --main-tex "${MAIN_TEX}" \
        --summary "${RESULTS_DIR}/cross_substrate_summary.json"
else
    echo "[3/3] SKIP: main.tex not found at ${MAIN_TEX}"
    echo "       (set MAIN_TEX=/path/to/paper/main.tex to enable)"
fi

echo "================================================================"
echo "Sprint 2 / Priority E — DONE"
echo "  cross_substrate_summary.json : ${RESULTS_DIR}/cross_substrate_summary.json"
echo "  sprint2_decision.json        : ${RESULTS_DIR}/sprint2_decision.json"
echo "  cross_substrate_table.tex    : ${RESULTS_DIR}/cross_substrate_table.tex"
echo "  data_md_patch.md             : ${RESULTS_DIR}/data_md_patch.md"
echo "  main_tex_macros_patch.tex    : ${RESULTS_DIR}/main_tex_macros_patch.tex"
echo "================================================================"
