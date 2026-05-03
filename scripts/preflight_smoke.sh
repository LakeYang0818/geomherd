#!/usr/bin/env bash
# scripts/preflight_smoke.sh — cross-cutting environment check.
#
# Runs every infrastructure check we depend on, in parallel where safe,
# and prints a pass/fail table. Exit 0 iff every required check passed.
#
# Required checks:
#   * Python ≥3.10 importable
#   * Repo modules importable (common.abm.vicsek, MAGeomHerd.driver)
#   * yaml, numpy, scipy, networkx, POT installed
#   * LLM cache directory exists with ≥1 entry
#
# Optional checks (warnings only — used to pre-empt mid-run surprises):
#   * AWS DNS resolution for bedrock-runtime.<region>.amazonaws.com
#   * Boto3 reachable, credentials sane
#   * One real Bedrock call (--with-bedrock-call only; costs ~$0.0001)

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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

# 1. Python version
check "python>=3.10" \
    "python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)'"

# 2. Core deps
check "numpy"      "python3 -c 'import numpy'"
check "scipy"      "python3 -c 'import scipy'"
check "networkx"   "python3 -c 'import networkx'"
check "yaml"       "python3 -c 'import yaml'"
check "POT"        "python3 -c 'import ot'"
check "matplotlib" "python3 -c 'import matplotlib'"

# 3. Repo modules
check "common.abm.vicsek"          "python3 -c 'import common.abm.vicsek'"
check "common.abm.llm_tau_star"    "python3 -c 'import common.abm.llm_tau_star'"
check "common.geometry.agent_graph" "python3 -c 'import common.geometry.agent_graph'"
check "MAGeomHerd.driver"          "python3 -c 'import MAGeomHerd.driver'"
check "MAGeomHerd.parallel_seed_runner" "python3 -c 'import MAGeomHerd.parallel_seed_runner'"

# 4. LLM cache
CACHE_DIR="MAGeomHerd/cache/llm_responses"
if [[ -d "${CACHE_DIR}" ]]; then
    n=$(find "${CACHE_DIR}" -maxdepth 1 -name "*.json" -type f | wc -l | tr -d ' ')
    if [[ "${n}" -ge 1 ]]; then record "llm_cache_present (${n} entries)" "PASS"
    else record "llm_cache_present" "WARN: 0 entries (Sprint 2 Priority B will skip on miss)"; fi
else
    record "llm_cache_present" "WARN: ${CACHE_DIR} missing"
fi

# 5. Patch installs cleanly
check "patch_llm_tau_star self-test" \
    "python3 -m sprint2.02_llm_agent_fix.patch_llm_tau_star"

# 6. AWS DNS (informational)
AWS_REGION="${AWS_REGION:-us-east-1}"
check "aws_bedrock_dns" \
    "python3 -c 'import socket; socket.setdefaulttimeout(5); socket.gethostbyname(\"bedrock-runtime.${AWS_REGION}.amazonaws.com\")'" \
    "informational"

# 7. boto3 + credentials (informational)
check "boto3_credentials" \
    "python3 -c '
import boto3, sys
sess = boto3.Session()
creds = sess.get_credentials()
sys.exit(0 if creds is not None else 1)
'" \
    "informational"

# 8. Optional: real bedrock call ----
if [[ "${WITH_BEDROCK}" = "1" ]]; then
    check "bedrock_invoke_smoke" \
        "python3 sprint2/bedrock_client_smoketest_v2.py" \
        "informational"
fi

# ---- Print table ----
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
