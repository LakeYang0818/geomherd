#!/usr/bin/env bash
# Sprint 4 master runner.
#
# S1, S2, S3 run in parallel (independent inputs from Sprint 2 outputs).
# S4 runs sequentially after they all complete — it audits their outputs.
#
# Honors:
#   SPRINT4_RUN_S1=0    skip S1 (App E sensitivity sweeps; long-pole)
#   SPRINT4_RUN_S2=0    skip S2 (cross-substrate forecasting)
#   SPRINT4_RUN_S3=0    skip S3 (App H geometry diagnostics)
#   SPRINT4_RUN_S4=0    skip S4 (camera-ready audit)
#   S1_QUICK=1          5 seeds per S1 cell (~20 min instead of ~3h)
#   S1_ALLOW_PSEUDO=1   emit pseudo S1 if Sprint 2 prereqs are missing
#   SPRINT4_FAIL_FAST=1 abort on first failure
#   FORCE=1             ignore existing summary.json files
#
# No associative arrays — compatible with macOS /bin/bash 3.2 and set -u.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SPRINT4_RESULTS="${REPO_ROOT}/MAGeomHerd/results/sprint_4"
mkdir -p "${SPRINT4_RESULTS}"

parallel_skip_var() {
  case "$1" in
    S1) echo "SPRINT4_RUN_S1" ;;
    S2) echo "SPRINT4_RUN_S2" ;;
    S3) echo "SPRINT4_RUN_S3" ;;
    *)  echo "" ;;
  esac
}

parallel_script() {
  case "$1" in
    S1) echo "S1_appE_sensitivity/run_S1.sh" ;;
    S2) echo "S2_e3_cross_substrate/run_S2.sh" ;;
    S3) echo "S3_appH_geom_diag/run_S3.sh" ;;
    *)  echo "" ;;
  esac
}

START="$(date -u +%FT%TZ)"
echo "===> Sprint 4 starting at ${START}"

LAUNCHED_TASKS=()
LAUNCHED_PIDS=()

for task in S1 S2 S3; do
  sv="$(parallel_skip_var "${task}")"
  if [[ -n "${sv}" && "${!sv:-1}" == "0" ]]; then
    echo "[skip] ${task}"
    declare "${task}_STATUS=SKIPPED"
    continue
  fi
  log="/tmp/sprint4_${task}.log"
  echo "[launch] ${task}  log: ${log}"
  bash "${SCRIPT_DIR}/$(parallel_script "${task}")" > "${log}" 2>&1 &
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
    echo "[FAIL] ${task} rc=${rc}  see /tmp/sprint4_${task}.log"
    overall_rc=1
    if [[ "${SPRINT4_FAIL_FAST:-0}" == "1" ]]; then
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

for task in S1 S2 S3; do
  vn="${task}_STATUS"
  if ! declare -p "${vn}" &>/dev/null; then
    declare "${vn}=NOT_LAUNCHED"
  fi
done

if [[ "${SPRINT4_RUN_S4:-1}" == "1" ]]; then
  echo "[launch] S4 (camera-ready audit)"
  if bash "${SCRIPT_DIR}/S4_camera_ready/run_S4.sh" > /tmp/sprint4_S4.log 2>&1; then
    declare S4_STATUS=OK
    echo "[ok]  S4"
  else
    rc=$?
    declare S4_STATUS="FAIL(rc=${rc})"
    echo "[FAIL] S4 rc=${rc}  see /tmp/sprint4_S4.log"
    overall_rc=1
  fi
else
  declare S4_STATUS=SKIPPED
fi

END="$(date -u +%FT%TZ)"

status_json="{"
first=1
for task in S1 S2 S3 S4; do
  vn="${task}_STATUS"
  eval "st=\${${vn}}"
  if [[ ${first} -eq 0 ]]; then status_json+=","; fi
  first=0
  status_json+="\"${task}\":\"${st}\""
done
status_json+="}"
cat > "${SPRINT4_RESULTS}/run.json" <<EOF
{
  "sprint": 4,
  "started_utc":  "${START}",
  "finished_utc": "${END}",
  "overall_rc": ${overall_rc},
  "task_status": ${status_json}
}
EOF

echo "===> Sprint 4 finished at ${END} (rc=${overall_rc})"
echo "     Per-task summaries: ${SPRINT4_RESULTS}/<task>/summary.json"
echo "     Run record:         ${SPRINT4_RESULTS}/run.json"
exit ${overall_rc}
