#!/usr/bin/env bash
# run_local.sh — local model-training launcher.
#
# Pipeline (in order):
#   1. Hard pytest gate: `pytest GeomHerd/tests` must pass before any training.
#      Override with SKIP_TESTS=1 only if you know what you are doing.
#   2. E1 head-to-head training (GeomHerd/experiments/e1/run_all.sh).
#   3. Sprint 2 master runner.
#   4. Sprint 3 master runner.
#   5. Sprint 4 master runner (chained after Sprint 2).
#
# Env knobs:
#   SKIP_TESTS=1                   bypass the pytest gate (NOT recommended).
#   RUN_E1=0                       skip E1 headline run.
#   RUN_SPRINT2=0 / 3=0 / 4=0      skip individual sprints.
#   FOREGROUND=1                   run sprints in the foreground (else: nohup background).
#   PYTHON=python3                 override interpreter.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
PIDS_FILE=/tmp/run_local.pids
TS="$(date -u +%FT%TZ)"
: > "${PIDS_FILE}"

echo "================================================================"
echo " GeomHerd local launcher — ${TS}"
echo " repo root: ${REPO_ROOT}"
echo "================================================================"

if [[ "${SKIP_TESTS:-0}" == "1" ]]; then
  echo "[gate] SKIP_TESTS=1 — skipping pytest (NOT recommended)"
else
  echo "[gate] pytest GeomHerd/tests"
  if ! "${PYTHON}" -m pytest GeomHerd/tests -q --strict-markers; then
    echo "[gate] FAILED. Refusing to start training. Fix tests or set SKIP_TESTS=1." >&2
    exit 1
  fi
  echo "[gate] pytest passed."
fi

if [[ "${RUN_E1:-1}" == "1" ]]; then
  echo "[E1] launching ${REPO_ROOT}/GeomHerd/experiments/e1/run_all.sh"
  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    bash "${REPO_ROOT}/GeomHerd/experiments/e1/run_all.sh" 2>&1 | tee /tmp/e1_local.log
  else
    nohup bash "${REPO_ROOT}/GeomHerd/experiments/e1/run_all.sh" >/tmp/e1_local.log 2>&1 &
    E1_PID=$!
    echo "${E1_PID}" >>"${PIDS_FILE}"
    echo "[bg] E1 pid=${E1_PID} log=/tmp/e1_local.log"
  fi
else
  echo "[skip] E1"
fi

SPRINT2_PID=""
if [[ "${RUN_SPRINT2:-1}" == "1" ]]; then
  echo "[Sprint 2] launching"
  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    bash "${REPO_ROOT}/GeomHerd/experiments/sprint2/run_sprint2_all.sh" 2>&1 | tee /tmp/sprint2.log
  else
    nohup bash "${REPO_ROOT}/GeomHerd/experiments/sprint2/run_sprint2_all.sh" >/tmp/sprint2.log 2>&1 &
    SPRINT2_PID=$!
    echo "${SPRINT2_PID}" >>"${PIDS_FILE}"
    echo "[bg] Sprint 2 pid=${SPRINT2_PID} log=/tmp/sprint2.log"
  fi
else
  echo "[skip] Sprint 2"
fi

if [[ "${RUN_SPRINT3:-1}" == "1" ]]; then
  echo "[Sprint 3] launching"
  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    bash "${REPO_ROOT}/GeomHerd/experiments/sprint3/run_sprint3_all.sh" 2>&1 | tee /tmp/sprint3.log
  else
    nohup bash "${REPO_ROOT}/GeomHerd/experiments/sprint3/run_sprint3_all.sh" >/tmp/sprint3.log 2>&1 &
    SPRINT3_PID=$!
    echo "${SPRINT3_PID}" >>"${PIDS_FILE}"
    echo "[bg] Sprint 3 pid=${SPRINT3_PID} log=/tmp/sprint3.log"
  fi
else
  echo "[skip] Sprint 3"
fi

if [[ "${RUN_SPRINT4:-1}" == "1" ]]; then
  if [[ -n "${SPRINT2_PID}" && "${FOREGROUND:-0}" != "1" ]]; then
    echo "[chain] waiting on Sprint 2 (pid=${SPRINT2_PID}) before Sprint 4"
    if ! wait "${SPRINT2_PID}"; then
      echo "[chain] Sprint 2 failed — Sprint 4 will run with --allow-pseudo"
      export S1_ALLOW_PSEUDO=1
    fi
  fi
  echo "[Sprint 4] launching"
  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    bash "${REPO_ROOT}/GeomHerd/experiments/sprint4/run_sprint4_all.sh" 2>&1 | tee /tmp/sprint4.log
  else
    nohup bash "${REPO_ROOT}/GeomHerd/experiments/sprint4/run_sprint4_all.sh" >/tmp/sprint4.log 2>&1 &
    SPRINT4_PID=$!
    echo "${SPRINT4_PID}" >>"${PIDS_FILE}"
    echo "[bg] Sprint 4 pid=${SPRINT4_PID} log=/tmp/sprint4.log"
  fi
else
  echo "[skip] Sprint 4"
fi

echo "================================================================"
echo " Launches issued. PID file: ${PIDS_FILE}"
echo " Tail logs:  tail -F /tmp/e1_local.log /tmp/sprint2.log /tmp/sprint3.log /tmp/sprint4.log"
echo " Kill all:   pkill -F ${PIDS_FILE}"
echo "================================================================"
