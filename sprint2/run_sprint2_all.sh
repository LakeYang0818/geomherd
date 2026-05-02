#!/usr/bin/env bash
# =============================================================================
# Sprint 2 — master runner (Priority A → B → C → D → E)
#
# Invokes each Sprint 2 priority in dependency order and writes a master
# log + a top-level run.json to MAGeomHerd/results/sprint_2/.
#
# Per-priority defaults (all overridable via env):
#   SPRINT2_RUN_A=1            run Priority A (CTZ Path A)
#   SPRINT2_RUN_B=1            run Priority B (LLM-agent event fix)
#   SPRINT2_RUN_C=1            run Priority C (Vicsek out-of-domain)
#   SPRINT2_RUN_D=1            run Priority D (13F real-data retrospective)
#   SPRINT2_RUN_E=1            run Priority E (aggregation + manuscript sync)
#   SPRINT2_OFFLINE=0          1 = use cached EDGAR snapshots only (Priority D)
#   SPRINT2_FAIL_FAST=0        1 = abort on first priority failure
#
# Common defaults (also honored by each sub-runner):
#   REPO_ROOT, PYTHON, DATA_MD, MAIN_TEX
#
# Idempotency:
#   * Re-running this script after a fresh priority run overwrites the
#     prior `summary.json`, `cross_substrate_summary.json`, and the
#     bounded sentinel blocks in `data.md` / `paper/main.tex`.
#   * Existing prose and untouched macros are never mutated.
#
# Wall-clock budget: ~90 min cold (A: 30, B: 10, C: 25, D: 15, E: 10).
# =============================================================================

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SPRINT2_RESULTS="${REPO_ROOT}/MAGeomHerd/results/sprint_2"
PY="${PYTHON:-python3}"

SPRINT2_RUN_A="${SPRINT2_RUN_A:-1}"
SPRINT2_RUN_B="${SPRINT2_RUN_B:-1}"
SPRINT2_RUN_C="${SPRINT2_RUN_C:-1}"
SPRINT2_RUN_D="${SPRINT2_RUN_D:-1}"
SPRINT2_RUN_E="${SPRINT2_RUN_E:-1}"
SPRINT2_FAIL_FAST="${SPRINT2_FAIL_FAST:-0}"
export SPRINT2_OFFLINE="${SPRINT2_OFFLINE:-0}"

mkdir -p "${SPRINT2_RESULTS}"
MASTER_LOG="${SPRINT2_RESULTS}/run_sprint2_all.log"
RUN_JSON="${SPRINT2_RESULTS}/run.json"

# ---- helpers ----------------------------------------------------------------

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

run_priority() {
    local label="$1"
    local script="$2"
    local enabled="$3"
    local started ended status duration_s
    local log="${SPRINT2_RESULTS}/${label}.log"

    if [[ "${enabled}" != "1" ]]; then
        echo "[$(ts)] [SKIP ] ${label} (disabled via env)" | tee -a "${MASTER_LOG}"
        echo "{\"label\":\"${label}\",\"status\":\"SKIPPED\",\"started\":null,\"ended\":null,\"duration_s\":null,\"log\":null}"
        return 0
    fi
    if [[ ! -x "${script}" && ! -f "${script}" ]]; then
        echo "[$(ts)] [MISS ] ${label} script not found: ${script}" | tee -a "${MASTER_LOG}"
        echo "{\"label\":\"${label}\",\"status\":\"MISSING\",\"started\":null,\"ended\":null,\"duration_s\":null,\"log\":null}"
        return 1
    fi

    started="$(ts)"
    local t0=$SECONDS
    echo "[$(ts)] [START] ${label} :: ${script}" | tee -a "${MASTER_LOG}"
    set +e
    bash "${script}" 2>&1 | tee "${log}" >> "${MASTER_LOG}"
    status=${PIPESTATUS[0]}
    set -e
    ended="$(ts)"
    duration_s=$(( SECONDS - t0 ))

    if [[ ${status} -eq 0 ]]; then
        echo "[$(ts)] [DONE ] ${label} (${duration_s}s)" | tee -a "${MASTER_LOG}"
        echo "{\"label\":\"${label}\",\"status\":\"PASS\",\"started\":\"${started}\",\"ended\":\"${ended}\",\"duration_s\":${duration_s},\"log\":\"${log}\"}"
        return 0
    else
        echo "[$(ts)] [FAIL ] ${label} exit=${status} (${duration_s}s)" | tee -a "${MASTER_LOG}"
        echo "{\"label\":\"${label}\",\"status\":\"FAIL\",\"exit\":${status},\"started\":\"${started}\",\"ended\":\"${ended}\",\"duration_s\":${duration_s},\"log\":\"${log}\"}"
        return ${status}
    fi
}

# ---- preflight --------------------------------------------------------------

{
    echo "================================================================"
    echo "Sprint 2 master runner — $(ts)"
    echo "================================================================"
    echo "  REPO_ROOT         = ${REPO_ROOT}"
    echo "  SCRIPT_DIR        = ${SCRIPT_DIR}"
    echo "  SPRINT2_RESULTS   = ${SPRINT2_RESULTS}"
    echo "  PY                = ${PY}"
    echo "  RUN_A=${SPRINT2_RUN_A}  RUN_B=${SPRINT2_RUN_B}  RUN_C=${SPRINT2_RUN_C}  RUN_D=${SPRINT2_RUN_D}  RUN_E=${SPRINT2_RUN_E}"
    echo "  OFFLINE (D)       = ${SPRINT2_OFFLINE}"
    echo "  FAIL_FAST         = ${SPRINT2_FAIL_FAST}"
    echo "----------------------------------------------------------------"
} | tee -a "${MASTER_LOG}"

# ---- run priorities A-D -----------------------------------------------------

declare -a RECORDS=()
declare -a FAILED=()

run_one() {
    local label="$1" script="$2" enabled="$3"
    local rec
    if rec=$(run_priority "${label}" "${script}" "${enabled}"); then
        RECORDS+=("${rec}")
    else
        rc=$?
        RECORDS+=("${rec}")
        FAILED+=("${label}")
        if [[ "${SPRINT2_FAIL_FAST}" = "1" ]]; then
            echo "[$(ts)] FAIL_FAST: aborting after ${label}" | tee -a "${MASTER_LOG}"
            return ${rc}
        fi
    fi
    return 0
}

run_one "priority_A_ctz_path_a"   "${SCRIPT_DIR}/01_ctz_path_a/run_sprint_2a_ctz.sh"      "${SPRINT2_RUN_A}"
run_one "priority_B_llm_replay"   "${SCRIPT_DIR}/02_llm_agent_fix/run_sprint_2b_llm_replay.sh" "${SPRINT2_RUN_B}"
run_one "priority_C_vicsek"       "${SCRIPT_DIR}/03_vicsek/run_sprint_2c_vicsek.sh"        "${SPRINT2_RUN_C}"
run_one "priority_D_realdata"     "${SCRIPT_DIR}/04_realdata/run_sprint_2d_realdata.sh"    "${SPRINT2_RUN_D}"

# Priority E always runs after A-D unless explicitly disabled. It is
# safe to run with any subset of A-D having succeeded — the aggregator
# records "pending" for missing inputs.
run_one "priority_E_aggregate"    "${SCRIPT_DIR}/05_aggregate/run_sprint_2e_aggregate.sh"  "${SPRINT2_RUN_E}"

# ---- emit run.json ----------------------------------------------------------

{
    echo "{"
    echo "  \"started\": \"$(head -1 "${MASTER_LOG}" 2>/dev/null | sed -nE 's/.* — //p' || ts)\","
    echo "  \"ended\": \"$(ts)\","
    echo "  \"repo_root\": \"${REPO_ROOT}\","
    echo "  \"results_dir\": \"${SPRINT2_RESULTS}\","
    echo "  \"priorities\": ["
    n=${#RECORDS[@]}
    for ((i=0; i<n; i++)); do
        sep=","
        if [[ $i -eq $((n-1)) ]]; then sep=""; fi
        echo "    ${RECORDS[$i]}${sep}"
    done
    echo "  ],"
    if [[ ${#FAILED[@]} -eq 0 ]]; then
        echo "  \"verdict\": \"ALL_OK\""
    else
        printf '  "verdict": "PARTIAL_FAIL", "failed": ['
        for ((i=0; i<${#FAILED[@]}; i++)); do
            sep=","
            if [[ $i -eq $((${#FAILED[@]}-1)) ]]; then sep=""; fi
            printf '"%s"%s' "${FAILED[$i]}" "${sep}"
        done
        printf ']\n'
    fi
    echo "}"
} > "${RUN_JSON}"

{
    echo "================================================================"
    echo "Sprint 2 master runner — DONE $(ts)"
    if [[ ${#FAILED[@]} -eq 0 ]]; then
        echo "  verdict: ALL_OK"
    else
        echo "  verdict: PARTIAL_FAIL — failed: ${FAILED[*]}"
    fi
    echo "  log : ${MASTER_LOG}"
    echo "  json: ${RUN_JSON}"
    echo "================================================================"
} | tee -a "${MASTER_LOG}"

if [[ ${#FAILED[@]} -gt 0 ]]; then
    exit 2
fi
exit 0
