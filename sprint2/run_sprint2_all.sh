#!/usr/bin/env bash
# =============================================================================
# Sprint 2 — master runner (Priority A → B → C → D → E)
#
# Modes:
#   --smoke           run every enabled priority's smoke mode in sequence (~3 min).
#                     Confirms: env, AWS DNS, cache present, patch installs,
#                     E1 imports, Vicsek pipeline alive, aggregator wires together.
#   --full            run every enabled priority's full mode. Default.
#   --smoke-then-full smoke first; if all smokes PASS, immediately run full.
#
# Per-priority on/off via env (defaults shown):
#   SPRINT2_RUN_A=0   Priority A (CTZ); default disabled (DATA_SHEET §7)
#   SPRINT2_RUN_B=1   Priority B (LLM replay)
#   SPRINT2_RUN_C=1   Priority C (Vicsek)
#   SPRINT2_RUN_D=1   Priority D (13F realdata)
#   SPRINT2_RUN_E=1   Priority E (aggregate)
#   SPRINT2_FAIL_FAST=0  abort on first FAIL
#
# Wall-clock targets (c5.4xlarge):
#   --smoke:                     ≤ 3 min
#   --full (A=0):                30–40 min
#   --full (A=1):                ~90 min
#   --smoke-then-full (A=0):     ~35 min

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SPRINT2_RESULTS="${REPO_ROOT}/MAGeomHerd/results/sprint_2"
mkdir -p "${SPRINT2_RESULTS}"
MASTER_LOG="${SPRINT2_RESULTS}/run_sprint2_all.log"
RUN_JSON="${SPRINT2_RESULTS}/run.json"
export MASTER_LOG REPO_ROOT
# shellcheck disable=SC1091
source "${REPO_ROOT}/sprint2/_lib.sh"

PYTHON="${PYTHON:-python3}"
SPRINT2_RUN_A="${SPRINT2_RUN_A:-0}"
SPRINT2_RUN_B="${SPRINT2_RUN_B:-1}"
SPRINT2_RUN_C="${SPRINT2_RUN_C:-1}"
SPRINT2_RUN_D="${SPRINT2_RUN_D:-1}"
SPRINT2_RUN_E="${SPRINT2_RUN_E:-1}"
SPRINT2_FAIL_FAST="${SPRINT2_FAIL_FAST:-0}"
export SPRINT2_OFFLINE="${SPRINT2_OFFLINE:-0}"

MODE="full"
case "${1:-}" in
    --smoke)            MODE="smoke";          shift || true ;;
    --full)             MODE="full";           shift || true ;;
    --smoke-then-full)  MODE="smoke-then-full"; shift || true ;;
    "")                 MODE="full" ;;
    *) echo "Unknown arg: $1" >&2; exit 64 ;;
esac

declare -a RECORDS=() FAILED=()

run_priority() {
    local label="$1" script="$2" enabled="$3" priority_mode="$4"
    local started ended status duration_s
    local plog="${SPRINT2_RESULTS}/${label}.log"

    if [[ "${enabled}" != "1" ]]; then
        log "[SKIP ] ${label} (disabled via env)"
        RECORDS+=("{\"label\":\"${label}\",\"status\":\"SKIPPED\",\"mode\":\"${priority_mode}\"}")
        return 0
    fi
    if [[ ! -f "${script}" ]]; then
        log "[MISS ] ${label} script not found: ${script}"
        RECORDS+=("{\"label\":\"${label}\",\"status\":\"MISSING\",\"mode\":\"${priority_mode}\"}")
        FAILED+=("${label}")
        return 1
    fi

    started="$(ts)"
    local t0=$SECONDS
    log "[START] ${label} mode=${priority_mode} :: ${script}"

    set +e
    bash "${script}" "--${priority_mode}" 2>&1 | tee "${plog}" | tee -a "${MASTER_LOG}" >&2
    status=${PIPESTATUS[0]}
    set -e

    ended="$(ts)"
    duration_s=$(( SECONDS - t0 ))

    if [[ ${status} -eq 0 ]]; then
        log "[DONE ] ${label} (${duration_s}s)"
        RECORDS+=("{\"label\":\"${label}\",\"status\":\"PASS\",\"mode\":\"${priority_mode}\",\"started\":\"${started}\",\"ended\":\"${ended}\",\"duration_s\":${duration_s},\"log\":\"${plog}\"}")
        return 0
    else
        log "[FAIL ] ${label} exit=${status} (${duration_s}s)"
        RECORDS+=("{\"label\":\"${label}\",\"status\":\"FAIL\",\"mode\":\"${priority_mode}\",\"exit\":${status},\"started\":\"${started}\",\"ended\":\"${ended}\",\"duration_s\":${duration_s},\"log\":\"${plog}\"}")
        FAILED+=("${label}")
        if [[ "${SPRINT2_FAIL_FAST}" = "1" ]]; then return ${status}; fi
        return 0
    fi
}

dispatch() {
    local pri_mode="$1"
    local n_priorities=0
    for f in "${SPRINT2_RUN_A}" "${SPRINT2_RUN_B}" "${SPRINT2_RUN_C}" "${SPRINT2_RUN_D}" "${SPRINT2_RUN_E}"; do
        [[ "${f}" = "1" ]] && n_priorities=$((n_priorities+1))
    done
    local i=0
    log "================================================================"
    log "Sprint 2 dispatch — mode=${pri_mode}, ${n_priorities} priorities enabled"
    log "================================================================"

    i=$((i+1)); log "[${i}/${n_priorities}] priority_A_ctz_path_a"
    run_priority "priority_A_ctz_path_a" "${SCRIPT_DIR}/01_ctz_path_a/run_sprint_2a_ctz.sh" "${SPRINT2_RUN_A}" "${pri_mode}"

    i=$((i+1)); log "[${i}/${n_priorities}] priority_B_llm_replay"
    run_priority "priority_B_llm_replay" "${SCRIPT_DIR}/02_llm_agent_fix/run_sprint_2b_llm_replay.sh" "${SPRINT2_RUN_B}" "${pri_mode}"

    i=$((i+1)); log "[${i}/${n_priorities}] priority_C_vicsek"
    run_priority "priority_C_vicsek"     "${SCRIPT_DIR}/03_vicsek/run_sprint_2c_vicsek.sh"        "${SPRINT2_RUN_C}" "${pri_mode}"

    i=$((i+1)); log "[${i}/${n_priorities}] priority_D_realdata"
    run_priority "priority_D_realdata"   "${SCRIPT_DIR}/04_realdata/run_sprint_2d_realdata.sh"    "${SPRINT2_RUN_D}" "${pri_mode}"

    i=$((i+1)); log "[${i}/${n_priorities}] priority_E_aggregate"
    run_priority "priority_E_aggregate"  "${SCRIPT_DIR}/05_aggregate/run_sprint_2e_aggregate.sh"  "${SPRINT2_RUN_E}" "${pri_mode}"
}

# ---- Preflight banner ----
{
    echo "================================================================"
    echo "Sprint 2 master runner — $(ts)"
    echo "================================================================"
    echo "  REPO_ROOT       = ${REPO_ROOT}"
    echo "  SCRIPT_DIR      = ${SCRIPT_DIR}"
    echo "  SPRINT2_RESULTS = ${SPRINT2_RESULTS}"
    echo "  PYTHON          = ${PYTHON}"
    echo "  MODE            = ${MODE}"
    echo "  RUN_A=${SPRINT2_RUN_A}  RUN_B=${SPRINT2_RUN_B}  RUN_C=${SPRINT2_RUN_C}  RUN_D=${SPRINT2_RUN_D}  RUN_E=${SPRINT2_RUN_E}"
    echo "  OFFLINE (D)     = ${SPRINT2_OFFLINE}"
    echo "  FAIL_FAST       = ${SPRINT2_FAIL_FAST}"
    echo "----------------------------------------------------------------"
} | tee -a "${MASTER_LOG}"

# ---- Dispatch ----
case "${MODE}" in
    smoke)
        dispatch "smoke"
        ;;
    full)
        dispatch "full"
        ;;
    smoke-then-full)
        dispatch "smoke"
        if [[ ${#FAILED[@]} -ne 0 ]]; then
            log "smoke phase had failures: ${FAILED[*]} — NOT proceeding to full"
        else
            log "smoke PASS — proceeding to full"
            RECORDS=()
            FAILED=()
            dispatch "full"
        fi
        ;;
esac

# ---- run.json ----
{
    echo "{"
    echo "  \"started\": \"$(head -1 "${MASTER_LOG}" 2>/dev/null | sed -nE 's/.* — //p' || ts)\","
    echo "  \"ended\": \"$(ts)\","
    echo "  \"mode\": \"${MODE}\","
    echo "  \"repo_root\": \"${REPO_ROOT}\","
    echo "  \"results_dir\": \"${SPRINT2_RESULTS}\","
    echo "  \"priorities\": ["
    n=${#RECORDS[@]}
    for ((idx=0; idx<n; idx++)); do
        sep=","; [[ $idx -eq $((n-1)) ]] && sep=""
        echo "    ${RECORDS[$idx]}${sep}"
    done
    echo "  ],"
    if [[ ${#FAILED[@]} -eq 0 ]]; then
        echo "  \"verdict\": \"ALL_OK\""
    else
        printf '  "verdict": "PARTIAL_FAIL", "failed": ['
        for ((idx=0; idx<${#FAILED[@]}; idx++)); do
            sep=","; [[ $idx -eq $((${#FAILED[@]}-1)) ]] && sep=""
            printf '"%s"%s' "${FAILED[$idx]}" "${sep}"
        done
        printf ']\n'
    fi
    echo "}"
} > "${RUN_JSON}"

{
    echo "================================================================"
    echo "Sprint 2 master runner — DONE $(ts)"
    if [[ ${#FAILED[@]} -eq 0 ]]; then
        echo "  verdict: ALL_OK (mode=${MODE})"
    else
        echo "  verdict: PARTIAL_FAIL — failed: ${FAILED[*]}"
    fi
    echo "  log : ${MASTER_LOG}"
    echo "  json: ${RUN_JSON}"
    echo "================================================================"
} | tee -a "${MASTER_LOG}"

# Default exit 0 when partial fail so cloud run_sprints.sh still runs Sprint 4.
# Set SPRINT2_EXIT_NONZERO_ON_FAIL=1 for strict CI (exit 2 if any priority failed).
if [[ ${#FAILED[@]} -gt 0 ]]; then
    if [[ "${SPRINT2_EXIT_NONZERO_ON_FAIL:-0}" == "1" ]]; then
        exit 2
    fi
fi
exit 0
