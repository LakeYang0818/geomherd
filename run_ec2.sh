#!/usr/bin/env bash
# run_ec2.sh — drive the existing cloud/laptop pipeline (EC2 model running).
#
# Wraps the canonical 5-step laptop flow in cloud/laptop/* with a hard pytest
# gate up front, so we never sync broken code to S3 / launch instances that
# would later fail.
#
# Steps:
#   0. pytest GeomHerd/tests must pass (override with SKIP_TESTS=1).
#   1. cloud/laptop/2_sync_to_cloud.sh   — push current tree to S3.
#   2. cloud/laptop/3_launch.sh          — spin up EC2, run sprints/E1, auto-pull.
#
# Follow-ups (run manually as needed):
#   bash cloud/laptop/4_monitor.sh
#   bash cloud/laptop/5_pull_results.sh
#   bash cloud/laptop/6_teardown.sh
#
# Env knobs forwarded to laptop scripts (see cloud/README.md for full list):
#   RUN_E1_V34D_ONLY=1       run only the E1 v34d headline.
#   RUN_SPRINT_4=0           skip Sprint 4 on EC2.
#   RUN_V34C_SPRINT3_BUNDLE=1   regenerate v34c sprint3 bundle after Sprint 2.
#   INSTANCE_TYPE=c7i.8xlarge
#   E1_CONFIG=GeomHerd/configs/E1_headtohead_v34d_cws_binary.yaml
#
# Pre-req: cloud/laptop/1_setup_aws.sh has already been run once
# (writes cloud/config.env with S3_BUCKET / EC2_SG_ID).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
TS="$(date -u +%FT%TZ)"

echo "================================================================"
echo " GeomHerd EC2 launcher — ${TS}"
echo " repo root: ${REPO_ROOT}"
echo "================================================================"

if [[ ! -f "cloud/config.env" ]]; then
  echo "[ec2] cloud/config.env not found. Run cloud/laptop/1_setup_aws.sh first." >&2
  exit 1
fi

if [[ "${SKIP_TESTS:-0}" == "1" ]]; then
  echo "[gate] SKIP_TESTS=1 — skipping pytest (NOT recommended)"
else
  echo "[gate] pytest GeomHerd/tests"
  if ! "${PYTHON}" -m pytest GeomHerd/tests -q --strict-markers; then
    echo "[gate] FAILED. Refusing to push to S3 / launch EC2. Fix tests or set SKIP_TESTS=1." >&2
    exit 1
  fi
  echo "[gate] pytest passed."
fi

echo "[1/2] cloud/laptop/2_sync_to_cloud.sh — uploading repo to S3"
bash "${REPO_ROOT}/cloud/laptop/2_sync_to_cloud.sh"

echo "[2/2] cloud/laptop/3_launch.sh — launching EC2"
bash "${REPO_ROOT}/cloud/laptop/3_launch.sh"

echo "================================================================"
echo " EC2 launch issued. Follow-up commands:"
echo "   bash cloud/laptop/4_monitor.sh        # tail logs / poll status"
echo "   bash cloud/laptop/5_pull_results.sh   # rsync results back"
echo "   bash cloud/laptop/6_teardown.sh       # stop instance, leave bucket"
echo "================================================================"
