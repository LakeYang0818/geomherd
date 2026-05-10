#!/usr/bin/env bash
# GeomHerd/paper_assets/preflight_smoke.sh — cross-cutting environment check.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

WITH_BEDROCK=0
for arg in "$@"; do
    case "${arg}" in
        --with-bedrock-call) WITH_BEDROCK=1 ;;
        *) echo "Unknown arg: ${arg}" >&2; exit 64 ;;
    esac
done

declare -a CHECKS=()
declare -a STATUSES=()

record() {
    CHECKS+=("$1")
    STATUSES+=("$2")
}

check() {
    local name="$1" cmd="$2" required="${3:-required}"
    local out rc
    out=$(eval "${cmd}" 2>&1)
    rc=$?
    if [[ ${rc} -eq 0 ]]; then
        record "${name}" "PASS"
    else
        record "${name}" "FAIL(${required}): ${out}"
    fi
}

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

echo "================================================================"
echo "  GeomHerd preflight smoke ($(date -u +%FT%TZ))"
echo "  REPO_ROOT = ${REPO_ROOT}"
echo "================================================================"

check "python>=3.10" \
    "python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)'"

check "numpy"      "python3 -c 'import numpy'"
check "scipy"      "python3 -c 'import scipy'"
check "networkx"   "python3 -c 'import networkx'"
check "yaml"       "python3 -c 'import yaml'"
check "POT"        "python3 -c 'import ot'"
check "matplotlib" "python3 -c 'import matplotlib'"

check "common.abm.vicsek"          "python3 -c 'import GeomHerd.common.abm.vicsek'"
check "common.abm.llm_tau_star"    "python3 -c 'import GeomHerd.common.abm.llm_tau_star'"
check "common.geometry.agent_graph" "python3 -c 'import GeomHerd.common.geometry.agent_graph'"
check "GeomHerd.driver"          "python3 -c 'import GeomHerd.driver'"
check "GeomHerd.parallel_seed_runner" "python3 -c 'import GeomHerd.parallel_seed_runner'"

CACHE_DIR="GeomHerd/cache/llm_responses"
if [[ -d "${CACHE_DIR}" ]]; then
    n=$(find "${CACHE_DIR}" -maxdepth 1 -name "*.json" -type f | wc -l | tr -d ' ')
    if [[ "${n}" -ge 1 ]]; then record "llm_cache_present (${n} entries)" "PASS"
    else record "llm_cache_present" "WARN: 0 entries (Sprint 2 Priority B will skip on miss)"; fi
else
    record "llm_cache_present" "WARN: ${CACHE_DIR} missing"
fi

check "patch_llm_tau_star self-test" \
    "python3 -m GeomHerd.experiments.sprint2.02_llm_agent_fix.patch_llm_tau_star"

AWS_REGION="${AWS_REGION:-us-east-1}"
check "aws_bedrock_dns" \
    "python3 -c 'import socket; socket.setdefaulttimeout(5); socket.gethostbyname(\"bedrock-runtime.${AWS_REGION}.amazonaws.com\")'" \
    "informational"

check "boto3_credentials" \
    "python3 -c '
import boto3, sys
sess = boto3.Session()
creds = sess.get_credentials()
sys.exit(0 if creds is not None else 1)
'" \
    "informational"

if [[ "${WITH_BEDROCK}" = "1" ]]; then
    check "bedrock_invoke_smoke" \
        "python3 GeomHerd/experiments/sprint2/bedrock_client_smoketest_v2.py" \
        "informational"
fi

echo "----------------------------------------------------------------"
echo "  Results"
echo "----------------------------------------------------------------"
fail=0
n=${#CHECKS[@]}
for ((i=0; i<n; i++)); do
    case "${STATUSES[$i]}" in
        PASS) printf "  [PASS]  %s\n" "${CHECKS[$i]}" ;;
        WARN*) printf "  [WARN]  %s — %s\n" "${CHECKS[$i]}" "${STATUSES[$i]#WARN: }" ;;
        FAIL*\(informational*) printf "  [INFO-FAIL] %s — %s\n" "${CHECKS[$i]}" "${STATUSES[$i]}" ;;
        FAIL*) printf "  [FAIL]  %s — %s\n" "${CHECKS[$i]}" "${STATUSES[$i]}"; fail=$((fail+1)) ;;
    esac
done
echo "----------------------------------------------------------------"
if [[ ${fail} -eq 0 ]]; then
    echo "  PREFLIGHT OK ($(date -u +%FT%TZ))"
    exit 0
else
    echo "  PREFLIGHT FAIL: ${fail} required check(s) failed"
    exit 1
fi
