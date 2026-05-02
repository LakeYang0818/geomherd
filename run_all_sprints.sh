#!/usr/bin/env bash
# run_all_sprints.sh — single command to launch every job that can start now.
#
# Flow:
#   t = 0     : start Sprint 2 (5 priorities, ~90 min) and Sprint 3 (5 tasks,
#               ~50 min) in parallel. Both get backgrounded; we keep the PIDs.
#   t = 50min : Sprint 3 completes; reviewer-ready outputs in results/sprint_3/.
#   t = 90min : Sprint 2 completes; aggregator E has updated data.md and
#               main.tex with realized §4.4 numbers.
#   t = 90min : Sprint 4 launches (S1+S2+S3 in parallel, then S4 audit).
#   t ≈ 4.5h  : Sprint 4 finishes; camera-ready audit complete.
#
# All log files land in /tmp/. The PID file at /tmp/kickstart.pids lets you
# kill the whole tree with `pkill -F /tmp/kickstart.pids` if needed.
#
# Honors:
#   KICKSTART_SKIP_SPRINT2=1   don't launch Sprint 2 (it's already running)
#   KICKSTART_SKIP_SPRINT3=1   don't launch Sprint 3
#   KICKSTART_SKIP_SPRINT4=1   don't chain Sprint 4 (do it manually later)
#   KICKSTART_DRY_RUN=1        print the launch plan without running
#   KICKSTART_FOREGROUND=1     don't background — useful for debugging
#
# Usage (from repo root):
#   bash run_all_sprints.sh                  # full pipeline
#   KICKSTART_DRY_RUN=1 bash run_all_sprints.sh   # see plan only
#   KICKSTART_SKIP_SPRINT4=1 bash run_all_sprints.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PIDS_FILE=/tmp/kickstart.pids
TS="$(date -u +%FT%TZ)"

echo "================================================================"
echo " GeomHerd kickstart — launching all parallel sprint jobs"
echo " starting at ${TS}"
echo " repo root: ${REPO_ROOT}"
echo "================================================================"
> "${PIDS_FILE}"

if [[ "${KICKSTART_DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] would launch:"
  [[ "${KICKSTART_SKIP_SPRINT2:-0}" != "1" ]] && echo "  - sprint2/run_sprint2_all.sh  (~90 min)"
  [[ "${KICKSTART_SKIP_SPRINT3:-0}" != "1" ]] && echo "  - sprint3/run_sprint3_all.sh  (~50 min)"
  [[ "${KICKSTART_SKIP_SPRINT4:-0}" != "1" ]] && echo "  - sprint4/run_sprint4_all.sh (chained, after Sprint 2)"
  exit 0
fi

# Sanity: required directories.
for d in sprint2 sprint3 sprint4; do
  if [[ ! -d "${REPO_ROOT}/${d}" ]]; then
    echo "ERROR: ${REPO_ROOT}/${d} not found. Did you run from the right repo?"
    exit 2
  fi
done

# --- launch Sprint 2 ---
if [[ "${KICKSTART_SKIP_SPRINT2:-0}" != "1" ]]; then
  if [[ "${KICKSTART_FOREGROUND:-0}" == "1" ]]; then
    echo "[fg] Sprint 2 starting"
    bash "${REPO_ROOT}/sprint2/run_sprint2_all.sh" 2>&1 | tee /tmp/sprint2.log
    SPRINT2_PID=""
  else
    nohup bash "${REPO_ROOT}/sprint2/run_sprint2_all.sh" > /tmp/sprint2.log 2>&1 &
    SPRINT2_PID=$!
    echo ${SPRINT2_PID} >> "${PIDS_FILE}"
    echo "[bg] Sprint 2 launched, pid=${SPRINT2_PID}, log=/tmp/sprint2.log"
  fi
else
  echo "[skip] Sprint 2"
  SPRINT2_PID=""
fi

# --- launch Sprint 3 ---
if [[ "${KICKSTART_SKIP_SPRINT3:-0}" != "1" ]]; then
  if [[ "${KICKSTART_FOREGROUND:-0}" == "1" ]]; then
    echo "[fg] Sprint 3 starting"
    bash "${REPO_ROOT}/sprint3/run_sprint3_all.sh" 2>&1 | tee /tmp/sprint3.log
    SPRINT3_PID=""
  else
    nohup bash "${REPO_ROOT}/sprint3/run_sprint3_all.sh" > /tmp/sprint3.log 2>&1 &
    SPRINT3_PID=$!
    echo ${SPRINT3_PID} >> "${PIDS_FILE}"
    echo "[bg] Sprint 3 launched, pid=${SPRINT3_PID}, log=/tmp/sprint3.log"
  fi
else
  echo "[skip] Sprint 3"
  SPRINT3_PID=""
fi

# --- chain Sprint 4 ---
if [[ "${KICKSTART_SKIP_SPRINT4:-0}" != "1" ]]; then
  # Wait on Sprint 2 (Sprint 4 depends on it). Sprint 3 is independent.
  if [[ -n "${SPRINT2_PID}" ]]; then
    echo "[chain] waiting on Sprint 2 (pid=${SPRINT2_PID}) before launching Sprint 4..."
    wait "${SPRINT2_PID}"
    SP2_RC=$?
    if [[ ${SP2_RC} -ne 0 ]]; then
      echo "[chain] Sprint 2 failed (rc=${SP2_RC}). Sprint 4 will run with --allow-pseudo."
      export S1_ALLOW_PSEUDO=1
    fi
  fi
  echo "[bg] Sprint 4 launching at $(date -u +%FT%TZ)"
  nohup bash "${REPO_ROOT}/sprint4/run_sprint4_all.sh" > /tmp/sprint4.log 2>&1 &
  SPRINT4_PID=$!
  echo ${SPRINT4_PID} >> "${PIDS_FILE}"
  echo "[bg] Sprint 4 launched, pid=${SPRINT4_PID}, log=/tmp/sprint4.log"
else
  echo "[skip] Sprint 4 (run manually after Sprint 2 closes)"
fi

echo "================================================================"
echo " Kickstart issued. PID file: ${PIDS_FILE}"
echo " To watch:    tail -F /tmp/sprint2.log /tmp/sprint3.log /tmp/sprint4.log"
echo " To kill all: pkill -F ${PIDS_FILE}"
echo "================================================================"
