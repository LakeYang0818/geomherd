#!/usr/bin/env bash
# Shared helpers for Sprint 2 runners.
# Source from each sub-runner: source "${REPO_ROOT}/sprint2/_lib.sh"
# Provides:
#   ts            : ISO-8601 UTC timestamp
#   log           : ts-prefixed message to stderr + master log
#   stream_run    : run command, tee output to a per-step log, preserve exit code
#   require_file  : assert a file exists or fail the runner
#   pyrun         : run python with PYTHONPATH safely set under set -u
#   ensure_python_path : export PYTHONPATH including REPO_ROOT, set -u safe
#   gate_check    : read summary.json, echo verdict, fail if not PASS

set -uo pipefail

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

log() {
    local msg="$*"
    if [[ -n "${MASTER_LOG:-}" ]]; then
        printf "[%s] %s\n" "$(ts)" "${msg}" | tee -a "${MASTER_LOG}" >&2
    else
        printf "[%s] %s\n" "$(ts)" "${msg}" >&2
    fi
}

ensure_python_path() {
    export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
}

pyrun() {
    ensure_python_path
    "${PYTHON:-python3}" -u "$@"
}

require_file() {
    local path="$1"
    local label="${2:-${path}}"
    if [[ ! -f "${path}" ]]; then
        log "ERROR: required file missing: ${label}"
        return 2
    fi
    return 0
}

stream_run() {
    local logfile="$1"
    shift
    log "START: $*"
    local rc
    set +e
    "$@" 2>&1 | tee "${logfile}"
    rc=${PIPESTATUS[0]}
    set -e
    log "EXIT ${rc}: $*"
    return ${rc}
}

gate_check() {
    local summary_json="$1"
    local must_be="${2:-PASS}"
    if [[ ! -f "${summary_json}" ]]; then
        log "GATE: summary.json missing — verdict UNKNOWN"
        return 3
    fi
    local verdict
    verdict=$(pyrun -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('gate',{}).get('verdict','UNKNOWN'))" "${summary_json}")
    log "GATE verdict=${verdict} (required=${must_be})"
    if [[ "${verdict}" != "${must_be}" ]]; then
        return 1
    fi
    return 0
}

format_progress() {
    local done_count="$1" total="$2" elapsed_s="$3"
    local pct=0
    if [[ "${total}" -gt 0 ]]; then pct=$(( 100 * done_count / total )); fi
    local rate eta
    if [[ "${done_count}" -gt 0 && "${elapsed_s}" -gt 0 ]]; then
        rate=$(awk "BEGIN{printf \"%.2f\", ${done_count}/${elapsed_s}}")
        eta=$(awk "BEGIN{printf \"%d\", (${total}-${done_count})/(${done_count}/${elapsed_s})}")
        printf "%d/%d (%d%%) rate=%s/s eta=%ds" "${done_count}" "${total}" "${pct}" "${rate}" "${eta}"
    else
        printf "%d/%d (%d%%)" "${done_count}" "${total}" "${pct}"
    fi
}
