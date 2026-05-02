#!/usr/bin/env bash
# Sprint 3 master runner.
#
# Runs the five Sprint 3 tasks (T2.3, T2.4, T3.2, T3.3, T3.5) in parallel.
# All tasks read closed Sprint 1.5c CWS data (independent inputs) and write
# to disjoint output directories — no race conditions.
#
# Honors:
#   SPRINT3_RUN_T23=0    skip T2.3
#   SPRINT3_RUN_T24=0    skip T2.4
#   SPRINT3_RUN_T32=0    skip T3.2
#   SPRINT3_RUN_T33=0    skip T3.3
#   SPRINT3_RUN_T35=0    skip T3.5
#   SPRINT3_FAIL_FAST=1  abort on first failure (default: aggregate + report)
#   FORCE=1              ignore existing summary.json files, re-run everything
#
# Log files land in /tmp/sprint3_<task>.log and the master summary is written
# to results/sprint_3/run.json on completion.
#
# No associative arrays — compatible with macOS /bin/bash 3.2 and set -u.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SPRINT3_RESULTS="${REPO_ROOT}/results/sprint_3"
mkdir -p "${SPRINT3_RESULTS}"

task_skip_var() {
  case "$1" in
    T2_3) echo "SPRINT3_RUN_T23" ;;
    T2_4) echo "SPRINT3_RUN_T24" ;;
    T3_2) echo "SPRINT3_RUN_T32" ;;
    T3_3) echo "SPRINT3_RUN_T33" ;;
    T3_5) echo "SPRINT3_RUN_T35" ;;
    *)    echo "" ;;
  esac
}

task_script() {
  case "$1" in
    T2_3) echo "T2_3_veff_bic/run_T2_3.sh" ;;
    T2_4) echo "T2_4_cck_regression/run_T2_4.sh" ;;
    T3_2) echo "T3_2_veff_baselines/run_T3_2.sh" ;;
    T3_3) echo "T3_3_firing_time/run_T3_3.sh" ;;
    T3_5) echo "T3_5_afr3_vs_orc/run_T3_5.sh" ;;
    *)    echo "" ;;
  esac
}

START="$(date -u +%FT%TZ)"
echo "===> Sprint 3 starting at ${START}"

LAUNCHED_TASKS=()
LAUNCHED_PIDS=()

for task in T2_3 T2_4 T3_2 T3_3 T3_5; do
  sk="$(task_skip_var "${task}")"
  if [[ -n "${sk}" && "${!sk:-1}" == "0" ]]; then
    echo "[skip] ${task}"
    declare "${task}_STATUS=SKIPPED"
    continue
  fi
  log="/tmp/sprint3_${task}.log"
  echo "[launch] ${task}  log: ${log}"
  bash "${SCRIPT_DIR}/$(task_script "${task}")" > "${log}" 2>&1 &
  LAUNCHED_TASKS+=("${task}")
  LAUNCHED_PIDS+=($!)
done

overall_rc=0
for i in "${!LAUNCHED_TASKS[@]}"; do
  task="${LAUNCHED_TASKS[i]}"
  pid="${LAUNCHED_PIDS[i]}"
  if wait "${pid}"; then
    declare "${task}_STATUS=OK"
    echo "[ok]  ${task}"
  else
    rc=$?
    declare "${task}_STATUS=FAIL(rc=${rc})"
    echo "[FAIL] ${task} rc=${rc}  see /tmp/sprint3_${task}.log"
    overall_rc=1
    if [[ "${SPRINT3_FAIL_FAST:-0}" == "1" ]]; then
      echo "fail-fast: killing remaining tasks"
      for j in "${!LAUNCHED_TASKS[@]}"; do
        if [[ "${j}" -gt "${i}" ]]; then
          kill "${LAUNCHED_PIDS[j]}" 2>/dev/null || true
        fi
      done
      break
    fi
  fi
done

for task in T2_3 T2_4 T3_2 T3_3 T3_5; do
  vn="${task}_STATUS"
  if ! declare -p "${vn}" &>/dev/null; then
    declare "${vn}=NOT_LAUNCHED"
  fi
done

END="$(date -u +%FT%TZ)"

status_json="{"
first=1
for task in T2_3 T2_4 T3_2 T3_3 T3_5; do
  vn="${task}_STATUS"
  eval "st=\${${vn}}"
  if [[ ${first} -eq 0 ]]; then status_json+=","; fi
  first=0
  status_json+="\"${task}\":\"${st}\""
done
status_json+="}"
cat > "${SPRINT3_RESULTS}/run.json" <<EOF
{
  "sprint": 3,
  "started_utc":  "${START}",
  "finished_utc": "${END}",
  "overall_rc": ${overall_rc},
  "task_status": ${status_json}
}
EOF

echo "===> Sprint 3 finished at ${END} (rc=${overall_rc})"
echo "     Per-task summaries: ${SPRINT3_RESULTS}/<task>/summary.json"
echo "     Run record:         ${SPRINT3_RESULTS}/run.json"
exit ${overall_rc}
